"""FLUX denoising loop primitives used by the per-experiment run scripts.

The loop is deliberately dependency-light: the GPU adapter supplies prepared
Diffusers 0.39 transformer and scheduler callables. This keeps the experimental
state machine testable without copying either upstream implementation.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

from .endpoint import (
    SITE_METRIC_ORDERS,
    SITE_METRICS_COMPARISONS,
    SITE_METRICS_SCHEMA,
    relative_tensor_metrics,
)
from .hooks import (
    EXPECTED_FEATURE_SITES,
    FluxRootResidualHookBank,
    FluxTaylorHookBank,
)
from .taylor import TaylorHistory, clone_tree, detach_tree, future_weight, validate_fusion_weight
from .types import Action, ScheduleTrace

TransformerCall = Callable[[Any, int], Any]
SchedulerStep = Callable[[Any, int, Any], Any]
RngStateGetter = Callable[[], Any]
RngStateSetter = Callable[[Any], None]
RngStateDigest = Callable[[Any], str]
TrajectoryEventCallback = Callable[[Mapping[str, Any]], None]
_AGGREGATE_CACHE_METHODS = frozenset({"magcache", "teacache", "sencache", "d2cache"})
_TAYLOR_BASE_METHODS = frozenset({"taylorseer", "speca_o2"})
_EXPECTED_SITE_METRIC_ROWS = (
    EXPECTED_FEATURE_SITES
    * len(SITE_METRIC_ORDERS)
    * len(SITE_METRICS_COMPARISONS)
)


def _uses_historical_single_stream_fallback(
    method: str,
    completed_reflection_windows: int,
    first_reflection_left: int,
) -> bool:
    """Match the frozen fork's observed Dynamo fallback boundary.

    Aggregate arms whose first reflected interval starts at step zero switch
    the single-stream merge to eager execution after that interval.  A
    schedule with consecutive opening FULL anchors starts reflection later and
    remains on the compiled merge path.
    """

    return (
        method in _AGGREGATE_CACHE_METHODS
        and first_reflection_left == 0
        and completed_reflection_windows > 0
    )


def _requires_root_endpoint_full_refresh(method: str, reflection_backend: str) -> bool:
    """Match the fork's endpoint repair for Taylor bases with raw-root replay."""

    return method in _TAYLOR_BASE_METHODS and reflection_backend == "root_residual_linear"


def _add(left: Any, right: Any) -> Any:
    return left + right


def _subtract(left: Any, right: Any) -> Any:
    return left - right


def _scale(value: Any, factor: float) -> Any:
    return value * factor


def _linear_interpolate(left: Any, right: Any, weight: float) -> Any:
    """Match the historical raw-root ``torch.lerp`` operation exactly."""

    if weight == 0.0:
        return clone_tree(left)
    if weight == 1.0:
        return clone_tree(right)
    if hasattr(left, "lerp"):
        return left.lerp(right, weight)
    return left + (right - left) * weight


@dataclass(slots=True)
class PrimaryResidualPath:
    """Concrete FULL/REUSE/PREDICT state owned by the base method."""

    method: str
    previous: Any | None = None
    older: Any | None = None
    interval_score: float = 0.0
    accumulated_score: float = 0.0
    counts: dict[str, int] = field(default_factory=lambda: {action.value: 0 for action in Action})

    def full(self, output: Any, *, completed_interval_score: float = 0.0) -> Any:
        previous = self.previous
        if (
            self.method == "d2cache"
            and previous is not None
            and hasattr(previous, "to")
        ):
            # ``older`` is read-only until the next FULL. Keep its exact BF16
            # bytes on the host so it does not inflate Taylor reflection peak
            # memory; PREDICT moves it back only at the lower-memory primary
            # recurrence boundary.
            self.older = previous.detach().to("cpu")
        else:
            self.older = previous
        # Residual tensors are immutable after inference transactions commit,
        # so ownership can be shared with the root Taylor history.
        self.previous = detach_tree(output)
        self.interval_score = float(completed_interval_score)
        self.accumulated_score = 0.0
        self.counts[Action.FULL.value] += 1
        return output

    def reuse(self) -> Any:
        if self.method not in {"magcache", "teacache", "sencache"}:
            raise RuntimeError(f"{self.method} does not own a REUSE path")
        if self.previous is None:
            raise RuntimeError("REUSE requires a committed FULL residual")
        self.counts[Action.REUSE.value] += 1
        return detach_tree(self.previous)

    def predict_d2(self, mapped_score: float, *, epsilon: float = 1e-12) -> Any:
        """Apply the frozen signed D2 residual recurrence on the current path."""

        if self.method != "d2cache":
            raise RuntimeError(f"{self.method} does not own D2 prediction")
        if self.previous is None:
            raise RuntimeError("D2 PREDICT requires a committed FULL residual")
        candidate = self.accumulated_score + float(mapped_score)
        denominator = self.interval_score + float(epsilon)
        if not math.isfinite(candidate) or not math.isfinite(denominator) or denominator == 0:
            raise RuntimeError("invalid signed D2 scale")
        scale = candidate / denominator
        if self.older is None:
            predicted = detach_tree(self.previous)
        else:
            older = self.older
            if hasattr(older, "to") and hasattr(self.previous, "device"):
                older = older.to(self.previous.device)
            signed_delta = _subtract(self.previous, older)
            if hasattr(signed_delta, "mul_"):
                # ``signed_delta`` is a fresh tensor. Reuse its allocation for
                # scaling so the D2 recurrence does not peak with both a raw
                # and a scaled 24 MiB FLUX residual.
                scaled_delta = signed_delta.mul_(scale)
            else:
                scaled_delta = _scale(signed_delta, scale)
            predicted = _add(self.previous, scaled_delta)
        self.accumulated_score = candidate
        self.counts[Action.PREDICT.value] += 1
        return predicted

    def replace_reflected_endpoint(self, output: Any) -> None:
        """Make the reflected endpoint the base cache's next committed anchor."""

        self.previous = detach_tree(output)


@dataclass(frozen=True, slots=True)
class LoopResult:
    latent: Any
    primary_counts: Mapping[str, int]
    hook_counts: Mapping[str, int]
    reflected_windows: tuple[tuple[int, int], ...]
    policy_scores: tuple[float | None, ...]
    endpoint_records: tuple[Mapping[str, Any], ...]
    endpoint_observe_full_calls: int
    endpoint_refresh_full_calls: int
    scheduler_calls: int


def _copy_histories(
    histories: Mapping[str, TaylorHistory],
) -> dict[str, TaylorHistory]:
    """Snapshot immutable Taylor factors without duplicating GPU storage."""

    copied: dict[str, TaylorHistory] = {}
    for site, history in histories.items():
        target = TaylorHistory(max_order=history.max_order)
        target.anchor_step = history.anchor_step
        # FULL commits replace complete factor dictionaries and never mutate a
        # committed tensor in place. A detached snapshot therefore remains
        # transactionally isolated while sharing multi-GiB FLUX allocations.
        # ``detach_tree`` still copies mutable NumPy fixtures in CPU tests.
        target.factors = {
            order: detach_tree(value) for order, value in history.factors.items()
        }
        copied[site] = target
    return copied


def _endpoint_diagnostic_histories(
    hook_bank: FluxTaylorHookBank,
    *,
    past_histories: Mapping[str, TaylorHistory],
    provisional_histories: Mapping[str, TaylorHistory],
    canonical_histories: Mapping[str, TaylorHistory],
) -> dict[str, Mapping[str, TaylorHistory]]:
    """Register the three existing history states without cloning their tensors."""

    feature_sites = tuple(hook_bank.feature_sites)
    if len(feature_sites) != EXPECTED_FEATURE_SITES or len(
        set(feature_sites)
    ) != EXPECTED_FEATURE_SITES:
        raise RuntimeError("endpoint diagnostics require exactly 95 canonical histories")
    states: dict[str, Mapping[str, TaylorHistory]] = {
        "past_anchor": past_histories,
        "provisional_full": provisional_histories,
        "canonical_reconciled": canonical_histories,
    }
    for state, histories in states.items():
        if len(histories) != EXPECTED_FEATURE_SITES or set(histories) != set(feature_sites):
            raise RuntimeError(f"endpoint history state {state!r} does not cover 95 sites")
    return states


class FluxExperimentLoop:
    """Execute a frozen FLUX schedule and optional closed-window reflection."""

    def __init__(
        self,
        *,
        schedule: ScheduleTrace,
        transformer_call: TransformerCall,
        scheduler_step: SchedulerStep,
        primary: PrimaryResidualPath,
        hook_bank: FluxTaylorHookBank | None,
        root_hook_bank: FluxRootResidualHookBank | None,
        z_enabled: bool,
        fusion_weight: str = "linear",
        max_order: int = 2,
        reflection_backend: str = "taylorseer_block",
        expected_policy_trace: Sequence[float | None] | None = None,
        d2_denominator_epsilon: float = 1e-8,
        endpoint_diagnostic: str = "off",
        endpoint_site_diagnostics: bool = False,
        rng_state_getter: RngStateGetter | None = None,
        rng_state_setter: RngStateSetter | None = None,
        rng_state_digest: RngStateDigest | None = None,
        trajectory_callback: TrajectoryEventCallback | None = None,
    ) -> None:
        validate_fusion_weight(fusion_weight)
        self.schedule = schedule
        self.transformer_call = transformer_call
        self.scheduler_step = scheduler_step
        self.primary = primary
        self.hook_bank = hook_bank
        self.root_hook_bank = root_hook_bank
        self.z_enabled = z_enabled
        self.fusion_weight = fusion_weight
        self.max_order = max_order
        self.reflection_backend = reflection_backend
        self.expected_policy_trace = (
            tuple(expected_policy_trace) if expected_policy_trace is not None else None
        )
        if self.expected_policy_trace is not None and len(
            self.expected_policy_trace
        ) != len(schedule.decisions):
            raise ValueError("policy trace must match the frozen schedule")
        self.d2_denominator_epsilon = float(d2_denominator_epsilon)
        self.endpoint_diagnostic = endpoint_diagnostic
        self.endpoint_site_diagnostics = endpoint_site_diagnostics
        self.rng_state_getter = rng_state_getter
        self.rng_state_setter = rng_state_setter
        self.rng_state_digest = rng_state_digest
        self.trajectory_callback = trajectory_callback
        self.scheduler_calls = 0
        if z_enabled and reflection_backend == "taylorseer_block" and hook_bank is None:
            raise ValueError("+Z execution requires the complete FLUX Taylor hook bank")
        if (
            schedule.method in {"magcache", "teacache", "sencache", "d2cache"}
            and root_hook_bank is None
        ):
            raise ValueError("aggregate cache execution requires the FLUX root residual hook bank")
        if z_enabled and reflection_backend == "root_residual_linear" and root_hook_bank is None:
            raise ValueError("root-residual-linear reflection requires the root hook bank")
        if reflection_backend not in {"taylorseer_block", "root_residual_linear"}:
            raise ValueError("unsupported FLUX reflection backend")
        if endpoint_diagnostic not in {"off", "observe", "refresh"}:
            raise ValueError("endpoint_diagnostic must be off, observe, or refresh")
        if not isinstance(endpoint_site_diagnostics, bool):
            raise ValueError("endpoint_site_diagnostics must be a boolean")
        if endpoint_site_diagnostics and endpoint_diagnostic not in {"observe", "refresh"}:
            raise ValueError("endpoint site diagnostics require observe or refresh mode")
        if endpoint_diagnostic in {"observe", "refresh"}:
            if not (
                schedule.method == "taylorseer"
                and z_enabled
                and max_order == 1
                and fusion_weight == "linear"
                and reflection_backend == "taylorseer_block"
            ):
                raise ValueError(
                    "endpoint observation is restricted to canonical TaylorSeer+Z"
                )
            if (
                rng_state_getter is None
                or rng_state_setter is None
                or rng_state_digest is None
            ):
                raise ValueError("endpoint diagnostics require complete RNG state callbacks")
            assert hook_bank is not None
            if (
                len(hook_bank.feature_sites) != EXPECTED_FEATURE_SITES
                or len(set(hook_bank.feature_sites)) != EXPECTED_FEATURE_SITES
            ):
                raise ValueError("endpoint diagnostics require exactly 95 canonical FLUX sites")

    def _emit_trajectory(
        self,
        *,
        phase: str,
        step: int,
        action: Action | None,
        latent: Any,
        output: Any | None,
        window_left: int | None = None,
        window_right: int | None = None,
        published: bool | None = None,
    ) -> None:
        """Synchronously hand one exact trajectory state to the diagnostic recorder."""

        if self.trajectory_callback is None:
            return
        self.trajectory_callback(
            {
                "phase": phase,
                "step": step,
                "action": action.value if action is not None else None,
                "scheduler_call": self.scheduler_calls,
                "window_left": window_left,
                "window_right": window_right,
                "published": published,
                "latent": latent,
                "output": output,
            }
        )

    def _execute_transformer_step(
        self,
        latent: Any,
        step: int,
        action: Action,
        *,
        injected: Mapping[str, Any] | None = None,
        reflection_past: Mapping[str, TaylorHistory] | None = None,
        fusion_weight: str = "linear",
        reflection_left: int | None = None,
        reflection_right: int | None = None,
        eager_single_stream_merge: bool = False,
        injected_root_residual: Any | None = None,
        capture_root_residual: bool = False,
        use_taylor_hooks: bool = True,
        run_speca_probe: bool = False,
        run_policy_probe: bool = False,
        commit_policy_reference: bool = False,
    ) -> tuple[Any, Any, Mapping[str, Any], Any | None]:
        """Run transformer and scheduler inside the same hook transaction."""

        if injected_root_residual is not None and self.root_hook_bank is None:
            raise RuntimeError("root residual injection requires the root hook bank")
        if injected and not use_taylor_hooks:
            raise RuntimeError("feature injection requires Taylor hooks")
        root_session = None
        taylor_session = None
        with ExitStack() as stack:
            if self.hook_bank is not None and use_taylor_hooks:
                if action is Action.REUSE:
                    raise RuntimeError("Taylor feature hooks do not own aggregate REUSE")
                taylor_session = stack.enter_context(
                    self.hook_bank.transaction(
                        action,
                        step,
                        injected=injected,
                        reflection_past=reflection_past,
                        fusion_weight=fusion_weight,
                        reflection_left=reflection_left,
                        reflection_right=reflection_right,
                        eager_single_stream_merge=eager_single_stream_merge,
                        run_speca_probe=run_speca_probe,
                    )
                )
            # Enter the outer-path transaction last so it validates first on
            # unwind. A root failure is then propagated into the Taylor
            # transaction before any feature anchors can commit.
            if self.root_hook_bank is not None:
                root_session = stack.enter_context(
                    self.root_hook_bank.transaction(
                        action,
                        step,
                        bypass_blocks=injected_root_residual is not None,
                        capture_residual=capture_root_residual,
                        run_policy_probe=run_policy_probe,
                        commit_policy_reference=commit_policy_reference,
                        injected_residual=injected_root_residual,
                    )
                )
            output = self.transformer_call(latent, step)
            next_latent = self.scheduler_step(output, step, latent)
            self.scheduler_calls += 1
        observed = taylor_session.observed if taylor_session is not None else {}
        return output, next_latent, observed, root_session

    def _reflect(
        self,
        *,
        anchor_latent: Any,
        left: int,
        right: int,
        past_histories: Mapping[str, TaylorHistory],
        eager_single_stream_merge: bool,
    ) -> tuple[Any, Any, Any, Any]:
        """Replay one closed interval with past/future feature fusion."""

        assert self.hook_bank is not None
        latent = detach_tree(anchor_latent)
        endpoint_input = None
        endpoint_output = None
        endpoint_policy_input = None
        # ``anchor_latent`` is already the scheduler output at ``left``.
        # Replaying ``left`` again would advance the interval twice.
        for step in range(left + 1, right + 1):
            if step == right:
                endpoint_input = detach_tree(latent)
            output, latent, observed, root_session = self._execute_transformer_step(
                latent,
                step,
                Action.PREDICT,
                reflection_past=past_histories,
                fusion_weight=self.fusion_weight,
                reflection_left=left,
                reflection_right=right,
                eager_single_stream_merge=eager_single_stream_merge,
                # Only the closing replay residual is committed back to the
                # base cache. Intermediate reflected steps need the outer
                # projection but not a retained root-residual tensor.
                capture_root_residual=(
                    self.root_hook_bank is not None and step == right
                ),
                run_policy_probe=(
                    step == right
                    and self.root_hook_bank is not None
                    and self.schedule.method in {"teacache", "sencache", "d2cache"}
                ),
            )
            self._emit_trajectory(
                phase="replay",
                step=step,
                action=Action.PREDICT,
                latent=latent,
                output=output,
                window_left=left,
                window_right=right,
            )
            if step == right:
                endpoint_output = output
                if root_session is not None:
                    endpoint_output = root_session.staged_residual
                    endpoint_policy_input = root_session.policy_modulated_input
                # The old endpoint reconciliation rebuilds the future Taylor
                # factors from the past anchor and the fused closing feature.
                for site, value in observed.items():
                    if value is None:
                        raise RuntimeError(f"reflection endpoint did not expose {site!r}")
                    self.hook_bank.histories[site].commit(past_histories[site].stage(right, value))
        return latent, endpoint_input, endpoint_output, endpoint_policy_input

    def _reflect_root(
        self,
        *,
        anchor_latent: Any,
        left: int,
        right: int,
        past_history: TaylorHistory,
        future_history: TaylorHistory,
    ) -> tuple[Any, Any, Any, Any]:
        """Root-residual-linear ablation; it is never the canonical +Z path."""

        latent = detach_tree(anchor_latent)
        endpoint_input = None
        endpoint_output = None
        endpoint_policy_input = None
        for step in range(left + 1, right + 1):
            # This ablation interpolates the two raw FULL-anchor residuals.
            # It deliberately does not Taylor-predict either residual; the
            # frozen fork calls torch.lerp(root_past, root_future, weight).
            weight = future_weight(
                self.fusion_weight,
                step=step,
                left=left,
                right=right,
                order=self.max_order,
            )
            residual = _linear_interpolate(
                past_history.factors[0],
                future_history.factors[0],
                weight,
            )
            if step == right:
                endpoint_input = detach_tree(latent)
                endpoint_output = clone_tree(residual)
            _output, latent, _observed, root_session = self._execute_transformer_step(
                latent,
                step,
                Action.PREDICT,
                injected_root_residual=residual,
                capture_root_residual=step == right,
                use_taylor_hooks=False,
                run_policy_probe=(
                    step == right and self.schedule.method in {"teacache", "sencache", "d2cache"}
                ),
            )
            self._emit_trajectory(
                phase="replay",
                step=step,
                action=Action.PREDICT,
                latent=latent,
                output=_output,
                window_left=left,
                window_right=right,
            )
            if step == right and root_session is not None:
                if root_session.staged_residual is None:
                    raise RuntimeError("root reflection endpoint did not expose its residual")
                endpoint_output = root_session.staged_residual
                endpoint_policy_input = root_session.policy_modulated_input
        return latent, endpoint_input, endpoint_output, endpoint_policy_input

    def _refresh_root_endpoint(
        self,
        *,
        endpoint_input: Any,
        step: int,
        past_histories: Mapping[str, TaylorHistory],
    ) -> tuple[Any, Any]:
        """Recompute a replay-conditioned Taylor Base anchor at window close."""

        if self.hook_bank is None or self.root_hook_bank is None:
            raise RuntimeError("root endpoint FULL refresh requires Taylor and root hook banks")

        # The frozen fork discards the provisional future Taylor cache, stages
        # the closing FULL relative to the past anchor, and keeps that repaired
        # state only after the whole transformer/scheduler transaction succeeds.
        provisional_histories = _copy_histories(self.hook_bank.histories)
        self.hook_bank.histories = _copy_histories(past_histories)
        try:
            _output, refreshed_latent, _observed, root_session = (
                self._execute_transformer_step(
                    endpoint_input,
                    step,
                    Action.FULL,
                    capture_root_residual=True,
                )
            )
            if root_session is None or root_session.staged_residual is None:
                raise RuntimeError("root endpoint FULL refresh did not capture its residual")
        except Exception:
            self.hook_bank.histories = provisional_histories
            raise
        self.root_hook_bank.execution_counts["endpoint_refresh_FULL"] += 1
        return refreshed_latent, root_session.staged_residual

    def _observe_full_endpoint(
        self,
        endpoint_input: Any,
        step: int,
        *,
        past_histories: Mapping[str, TaylorHistory],
        provisional_histories: Mapping[str, TaylorHistory] | None,
    ) -> tuple[Any, tuple[Mapping[str, Any], ...] | None, dict[str, Any]]:
        """Run one transformer-only oracle and restore every mutable observer state."""

        if self.endpoint_diagnostic != "observe" or self.hook_bank is None:
            raise RuntimeError("endpoint oracle requested outside observe mode")
        assert self.rng_state_getter is not None
        assert self.rng_state_setter is not None
        assert self.rng_state_digest is not None
        if self.endpoint_site_diagnostics and provisional_histories is None:
            raise RuntimeError("endpoint site diagnostics lost provisional FULL histories")

        saved_histories = _copy_histories(self.hook_bank.histories)
        saved_counts = Counter(self.hook_bank.execution_counts)
        diagnostic_histories = (
            _endpoint_diagnostic_histories(
                self.hook_bank,
                past_histories=past_histories,
                provisional_histories=provisional_histories,
                canonical_histories=saved_histories,
            )
            if self.endpoint_site_diagnostics and provisional_histories is not None
            else None
        )
        rng_before = self.rng_state_getter()
        rng_before_digest = self.rng_state_digest(rng_before)
        oracle_after_digest = None
        try:
            with self.hook_bank.transaction(
                Action.FULL,
                step,
                diagnostic_only=True,
                diagnostic_histories=diagnostic_histories,
            ) as diagnostic_session:
                oracle_output = self.transformer_call(endpoint_input, step)
            oracle_after_digest = self.rng_state_digest(self.rng_state_getter())
        except BaseException as error:
            # A diagnostic call must never become the next Taylor anchor or
            # contaminate the paper-path counters, even if the oracle fails.
            self.hook_bank.histories = saved_histories
            self.hook_bank.execution_counts = saved_counts
            try:
                self.rng_state_setter(rng_before)
                restored_digest = self.rng_state_digest(self.rng_state_getter())
                if restored_digest != rng_before_digest:
                    raise RuntimeError("endpoint observer failed to restore RNG state")
            except BaseException as restoration_error:
                raise restoration_error from error
            raise

        self.hook_bank.histories = saved_histories
        self.hook_bank.execution_counts = saved_counts
        self.rng_state_setter(rng_before)
        restored_digest = self.rng_state_digest(self.rng_state_getter())
        if restored_digest != rng_before_digest:
            raise RuntimeError("endpoint observer failed to restore RNG state")
        site_metrics = (
            diagnostic_session.site_metrics if self.endpoint_site_diagnostics else None
        )
        if site_metrics is not None and len(site_metrics) != _EXPECTED_SITE_METRIC_ROWS:
            raise RuntimeError("endpoint observer did not finalize the 570-row site grid")
        return oracle_output, site_metrics, {
            "rng_before_sha256": rng_before_digest,
            "rng_after_oracle_sha256": oracle_after_digest,
            "rng_restored_sha256": restored_digest,
            "rng_restored_exact": True,
        }

    def _refresh_full_endpoint(
        self,
        endpoint_input: Any,
        step: int,
        past_histories: Mapping[str, TaylorHistory],
        provisional_full_histories: Mapping[str, TaylorHistory] | None,
    ) -> tuple[Any, tuple[Mapping[str, Any], ...] | None, dict[str, Any]]:
        """Publish one replay-conditioned FULL anchor without advancing the scheduler."""

        if self.endpoint_diagnostic != "refresh" or self.hook_bank is None:
            raise RuntimeError("endpoint refresh requested outside refresh mode")
        assert self.rng_state_getter is not None
        assert self.rng_state_setter is not None
        assert self.rng_state_digest is not None
        if self.endpoint_site_diagnostics and provisional_full_histories is None:
            raise RuntimeError("endpoint site diagnostics lost provisional FULL histories")

        rng_before = self.rng_state_getter()
        rng_before_digest = self.rng_state_digest(rng_before)
        refresh_after_digest = None
        rollback_histories = _copy_histories(self.hook_bank.histories)
        rollback_counts = Counter(self.hook_bank.execution_counts)
        diagnostic_histories = (
            _endpoint_diagnostic_histories(
                self.hook_bank,
                past_histories=past_histories,
                provisional_histories=provisional_full_histories,
                canonical_histories=rollback_histories,
            )
            if self.endpoint_site_diagnostics and provisional_full_histories is not None
            else None
        )
        self.hook_bank.histories = _copy_histories(past_histories)
        try:
            # Unlike observe mode, this normal FULL transaction intentionally
            # replaces the Taylor histories used by every later window.
            with self.hook_bank.transaction(
                Action.FULL,
                step,
                diagnostic_histories=diagnostic_histories,
            ) as diagnostic_session:
                refreshed_output = self.transformer_call(endpoint_input, step)
            refresh_after_digest = self.rng_state_digest(self.rng_state_getter())
            self.rng_state_setter(rng_before)
            restored_digest = self.rng_state_digest(self.rng_state_getter())
            if restored_digest != rng_before_digest:
                raise RuntimeError("endpoint refresh failed to restore RNG state")
        except BaseException as error:
            self.hook_bank.histories = rollback_histories
            self.hook_bank.execution_counts = rollback_counts
            try:
                self.rng_state_setter(rng_before)
                rollback_digest = self.rng_state_digest(self.rng_state_getter())
                if rollback_digest != rng_before_digest:
                    raise RuntimeError("endpoint refresh failed to roll back RNG state")
            except BaseException as restoration_error:
                raise restoration_error from error
            raise
        site_metrics = (
            diagnostic_session.site_metrics if self.endpoint_site_diagnostics else None
        )
        if site_metrics is not None and len(site_metrics) != _EXPECTED_SITE_METRIC_ROWS:
            self.hook_bank.histories = rollback_histories
            self.hook_bank.execution_counts = rollback_counts
            raise RuntimeError("endpoint refresh did not finalize the 570-row site grid")
        return refreshed_output, site_metrics, {
            "rng_before_sha256": rng_before_digest,
            "rng_after_oracle_sha256": refresh_after_digest,
            "rng_restored_sha256": restored_digest,
            "rng_restored_exact": True,
        }

    def run(self, initial_latent: Any) -> LoopResult:
        latent = clone_tree(initial_latent)
        self._emit_trajectory(
            phase="initial",
            step=-1,
            action=None,
            latent=latent,
            output=None,
        )
        anchor_step: int | None = None
        anchor_latent: Any | None = None
        past_histories: dict[str, TaylorHistory] | None = None
        # Canonical TaylorSeer reflection never reads root Taylor factors.
        # Maintain them only for the explicit root-residual-linear ablation.
        root_history = (
            TaylorHistory(max_order=self.max_order)
            if self.reflection_backend == "root_residual_linear"
            else None
        )
        past_root_history: TaylorHistory | None = None
        reflected_windows: list[tuple[int, int]] = []
        first_reflection_left: int | None = None
        policy_scores: list[float | None] = []
        endpoint_records: list[Mapping[str, Any]] = []
        endpoint_observe_full_calls = 0
        endpoint_refresh_full_calls = 0
        cached_since_anchor = False

        for decision in self.schedule.decisions:
            step = decision.step
            policy_method = self.schedule.method in {"teacache", "sencache", "d2cache"}
            provisional_input = (
                detach_tree(latent)
                if self.endpoint_diagnostic in {"observe", "refresh"}
                and decision.action is Action.FULL
                else None
            )
            if decision.action is Action.FULL:
                output, next_latent, _observed, root_session = self._execute_transformer_step(
                    latent,
                    step,
                    Action.FULL,
                    capture_root_residual=self.root_hook_bank is not None,
                    run_policy_probe=policy_method,
                    commit_policy_reference=self.schedule.method == "sencache",
                )
                root_residual = root_session.staged_residual if root_session is not None else None
                mapped_score = root_session.mapped_score if root_session is not None else None
                completed = self.primary.accumulated_score + float(mapped_score or 0.0)
                committed = root_residual if root_residual is not None else output
                self.primary.full(committed, completed_interval_score=completed)
                if root_residual is not None and root_history is not None:
                    root_history.commit(root_history.stage(step, root_residual))
            elif decision.action is Action.REUSE:
                residual = self.primary.reuse()
                output, next_latent, _observed, root_session = self._execute_transformer_step(
                    latent,
                    step,
                    Action.REUSE,
                    injected_root_residual=residual,
                    use_taylor_hooks=False,
                    run_policy_probe=policy_method,
                )
            elif self.schedule.method == "d2cache":

                def predict_current_d2(current_session: Any) -> Any:
                    if current_session.mapped_score is None:
                        raise RuntimeError("D2 PREDICT requires a current mapped score")
                    return self.primary.predict_d2(
                        current_session.mapped_score,
                        epsilon=self.d2_denominator_epsilon,
                    )

                output, next_latent, _observed, root_session = self._execute_transformer_step(
                    latent,
                    step,
                    Action.PREDICT,
                    injected_root_residual=predict_current_d2,
                    use_taylor_hooks=False,
                    run_policy_probe=True,
                )
            else:
                output, next_latent, _observed, root_session = self._execute_transformer_step(
                    latent,
                    step,
                    Action.PREDICT,
                    run_speca_probe=(
                        self.schedule.method == "speca_o2"
                        and decision.reason == "speca_predict"
                    ),
                )
                self.primary.counts[Action.PREDICT.value] += 1
            self._emit_trajectory(
                phase="primary",
                step=step,
                action=decision.action,
                latent=next_latent,
                output=output,
            )
            if root_session is None:
                policy_value = None
            elif self.schedule.method == "sencache":
                policy_value = getattr(root_session, "policy_relative_l1", None)
            else:
                policy_value = getattr(root_session, "mapped_score", None)
            policy_scores.append(policy_value)
            provisional_output = (
                detach_tree(output)
                if provisional_input is not None and decision.action is Action.FULL
                else None
            )
            provisional_latent = (
                detach_tree(next_latent)
                if provisional_input is not None and decision.action is Action.FULL
                else None
            )
            if self.expected_policy_trace is not None:
                expected = self.expected_policy_trace[step]
                if expected is None:
                    if policy_value is not None:
                        raise RuntimeError(
                            f"policy trace mismatch at step {step}: expected None"
                        )
                elif policy_value is None or not math.isclose(
                    float(policy_value),
                    float(expected),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise RuntimeError(
                        f"policy trace mismatch at step {step}: "
                        f"expected {expected!r}, observed {policy_value!r}"
                    )

            latent = next_latent
            # Policy scalars and committed cache state have been copied out.
            # Drop transaction-only root inputs before a FULL endpoint starts
            # its reflected replay, rather than carrying them into the peak.
            root_session = None
            output = None
            _observed = None
            next_latent = None

            if decision.action is not Action.FULL:
                cached_since_anchor = True
                self._emit_trajectory(
                    phase="committed",
                    step=step,
                    action=decision.action,
                    latent=latent,
                    output=None,
                )
                continue
            if self.z_enabled and anchor_step is not None and cached_since_anchor:
                assert anchor_latent is not None
                if first_reflection_left is None:
                    first_reflection_left = anchor_step
                provisional_site_histories = (
                    _copy_histories(self.hook_bank.histories)
                    if self.endpoint_site_diagnostics and self.hook_bank is not None
                    else None
                )
                if self.reflection_backend == "taylorseer_block":
                    assert self.hook_bank is not None and past_histories is not None
                    (
                        latent,
                        reflected_input,
                        reflected_output,
                        reflected_policy_input,
                    ) = self._reflect(
                        anchor_latent=anchor_latent,
                        left=anchor_step,
                        right=step,
                        past_histories=past_histories,
                        eager_single_stream_merge=_uses_historical_single_stream_fallback(
                            self.schedule.method,
                            len(reflected_windows),
                            first_reflection_left,
                        ),
                    )
                else:
                    assert past_root_history is not None and root_history is not None
                    (
                        latent,
                        reflected_input,
                        reflected_output,
                        reflected_policy_input,
                    ) = self._reflect_root(
                        anchor_latent=anchor_latent,
                        left=anchor_step,
                        right=step,
                        past_history=past_root_history,
                        future_history=root_history,
                    )
                    if _requires_root_endpoint_full_refresh(
                        self.schedule.method,
                        self.reflection_backend,
                    ):
                        assert past_histories is not None
                        latent, reflected_output = self._refresh_root_endpoint(
                            endpoint_input=reflected_input,
                            step=step,
                            past_histories=past_histories,
                        )
                self.primary.replace_reflected_endpoint(reflected_output)
                if self.root_hook_bank is not None:
                    self.root_hook_bank.replace_policy_endpoint(reflected_policy_input)
                if (
                    self.reflection_backend == "root_residual_linear"
                    and _requires_root_endpoint_full_refresh(
                        self.schedule.method,
                        self.reflection_backend,
                    )
                ):
                    assert past_root_history is not None and root_history is not None
                    root_history.commit(past_root_history.stage(step, reflected_output))
                reflected_windows.append((anchor_step, step))
                if self.endpoint_diagnostic in {"observe", "refresh"}:
                    if (
                        provisional_input is None
                        or provisional_output is None
                        or provisional_latent is None
                    ):
                        raise RuntimeError("endpoint observer lost the provisional FULL state")
                    if self.endpoint_diagnostic == "observe":
                        oracle_output, site_metrics, rng_record = self._observe_full_endpoint(
                            reflected_input,
                            step,
                            past_histories=past_histories,
                            provisional_histories=provisional_site_histories,
                        )
                        endpoint_observe_full_calls += 1
                        published = False
                    else:
                        oracle_output, site_metrics, rng_record = self._refresh_full_endpoint(
                            reflected_input,
                            step,
                            past_histories,
                            provisional_site_histories,
                        )
                        endpoint_refresh_full_calls += 1
                        self.primary.replace_reflected_endpoint(oracle_output)
                        published = True
                    self._emit_trajectory(
                        phase="endpoint_oracle",
                        step=step,
                        action=Action.FULL,
                        latent=reflected_input,
                        output=oracle_output,
                        window_left=anchor_step,
                        window_right=step,
                        published=published,
                    )
                    endpoint_record: dict[str, Any] = {
                        "schema_version": 3,
                        "window_index": len(endpoint_records),
                        "left_step": anchor_step,
                        "right_step": step,
                        "window_length": step - anchor_step,
                        "endpoint_diagnostic": self.endpoint_diagnostic,
                        "published_endpoint_output": (
                            "oracle_full" if published else "reflected"
                        ),
                        "provisional_vs_replayed_input": relative_tensor_metrics(
                            provisional_input,
                            reflected_input,
                        ),
                        "provisional_vs_replayed_latent": relative_tensor_metrics(
                            provisional_latent,
                            latent,
                        ),
                        "provisional_vs_oracle_output": relative_tensor_metrics(
                            provisional_output,
                            oracle_output,
                        ),
                        "reflected_vs_oracle_output": relative_tensor_metrics(
                            reflected_output,
                            oracle_output,
                        ),
                        **rng_record,
                    }
                    if site_metrics is not None:
                        endpoint_record.update(
                            {
                                "site_metrics_schema": SITE_METRICS_SCHEMA,
                                "site_metrics_comparisons": [
                                    dict(entry) for entry in SITE_METRICS_COMPARISONS
                                ],
                                "site_metrics_orders": list(SITE_METRIC_ORDERS),
                                "site_metrics": list(site_metrics),
                            }
                        )
                    endpoint_records.append(endpoint_record)
                if provisional_site_histories is not None:
                    provisional_site_histories.clear()
            self._emit_trajectory(
                phase="committed",
                step=step,
                action=decision.action,
                latent=latent,
                output=None,
            )
            anchor_step = step
            # Reflection starts after the past anchor's scheduler step, exactly
            # like the historical pipeline's ``anchor_latents`` snapshot.
            # Scheduler/transformer updates are out-of-place, so sharing this
            # immutable allocation avoids a redundant packed-latent clone.
            anchor_latent = detach_tree(latent)
            if self.hook_bank is not None:
                # The previous closed-window snapshot is dead at this point.
                # Release it before cloning the new anchor histories; otherwise
                # assignment evaluation briefly keeps three multi-GiB 95-site
                # banks alive and inflates the peak allocated-memory gate.
                if past_histories is not None:
                    past_histories.clear()
                past_histories = _copy_histories(self.hook_bank.histories)
            past_root_history = (
                _copy_histories({"root": root_history})["root"]
                if root_history is not None
                else None
            )
            cached_since_anchor = False

        return LoopResult(
            latent=latent,
            primary_counts=dict(self.primary.counts),
            hook_counts={
                **(dict(self.root_hook_bank.execution_counts) if self.root_hook_bank else {}),
                **(dict(self.hook_bank.execution_counts) if self.hook_bank else {}),
            },
            reflected_windows=tuple(reflected_windows),
            policy_scores=tuple(policy_scores),
            endpoint_records=tuple(endpoint_records),
            endpoint_observe_full_calls=endpoint_observe_full_calls,
            endpoint_refresh_full_calls=endpoint_refresh_full_calls,
            scheduler_calls=self.scheduler_calls,
        )
