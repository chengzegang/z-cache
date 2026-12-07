# Modified by the Z-Cache contributors. The Apache-2.0 FLUX block forwards use
# Diffusers hooks for prediction, fusion and replay. The Taylor kernels preserve
# the earlier research implementation's arithmetic. The 2026-12-07 FLUX release
# distributes the combined program under GPLv3. See THIRD_PARTY_NOTICES.md.
# Earlier FLUX adaptation: Copyright 2025 Black Forest Labs, The HuggingFace Team
# and The InstantX Team. All rights reserved.
"""Pinned Diffusers 0.39 hooks for the 95 FLUX Taylor feature sites."""

from __future__ import annotations

import importlib
import math
import re
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from .endpoint import (
    SITE_METRIC_ORDERS,
    SITE_METRICS_COMPARISONS,
    DeferredTensorMetricTerms,
    deferred_tensor_metric_terms,
    finalize_site_metrics,
)
from .taylor import (
    TaylorHistory,
    detach_tree,
    fuse_closed_window,
    future_weight,
    validate_fusion_weight,
)
from .types import Action

HOOK_NAME = "zcache_flux_taylor"
ROOT_HOOK_NAME = "zcache_flux_root_residual"
EXPECTED_FEATURE_SITES = 95
EXPECTED_INACTIVE_SITES = 76

_COMPILED_COMPUTE_VALUES: Any | None = None
_COMPILED_MERGE_VALUES: Any | None = None


class HookContractError(RuntimeError):
    """Raised when the pinned FLUX/Diffusers hook contract is violated."""


def _taylor_formula(
    factors: dict[int, Any],
    step: int,
    anchor_step: int,
) -> Any:
    """Mirror the frozen Taylor kernel's operation order exactly."""

    import torch

    offset = step - anchor_step
    output = torch.zeros_like(factors[0])
    for order in range(len(factors)):
        output += (1 / math.factorial(order)) * factors[order] * (offset**order)
    return output


def _compute_values(
    hidden_states: Any,
    gate: Any,
    factors: dict[int, Any],
    step: int,
    anchor_step: int,
) -> Any:
    """Fused Base Taylor prediction, gate, and residual add."""

    values = _taylor_formula(factors, step, anchor_step)
    return hidden_states + gate * values


def _merge_values(
    hidden_states: Any,
    gate: Any,
    past_factors: dict[int, Any],
    future_factors: dict[int, Any],
    step: int,
    future_anchor_step: int,
    past_anchor_step: int,
    weight: float,
) -> tuple[Any, Any]:
    """Fused closed-window Taylor interpolation and residual add."""

    past_values = _taylor_formula(past_factors, step, past_anchor_step)
    future_values = _taylor_formula(future_factors, step, future_anchor_step)
    merged_values = past_values * (1 - weight) + future_values * weight
    return hidden_states + gate * merged_values, merged_values


def _compiled_compute_values(
    hidden_states: Any,
    gate: Any,
    history: TaylorHistory,
    step: int,
    *,
    leaf_index: int | None = None,
) -> Any:
    """Compile the same boundary as the frozen FLUX fork on first use."""

    global _COMPILED_COMPUTE_VALUES
    if history.anchor_step is None or not history.factors:
        raise HookContractError("cannot predict before a complete FULL anchor")
    if _COMPILED_COMPUTE_VALUES is None:
        import torch

        _COMPILED_COMPUTE_VALUES = torch.compile(_compute_values)
    factors = (
        history.factors
        if leaf_index is None
        else {order: value[leaf_index] for order, value in history.factors.items()}
    )
    return _COMPILED_COMPUTE_VALUES(
        hidden_states,
        gate,
        factors,
        step,
        history.anchor_step,
    )


def _compiled_merge_values(
    hidden_states: Any,
    gate: Any,
    past_history: TaylorHistory,
    future_history: TaylorHistory,
    *,
    step: int,
    weight: float,
    leaf_index: int | None = None,
) -> tuple[Any, Any]:
    """Compile the frozen past/future merge boundary on first use."""

    global _COMPILED_MERGE_VALUES
    if (
        past_history.anchor_step is None
        or future_history.anchor_step is None
        or not past_history.factors
        or not future_history.factors
    ):
        raise HookContractError("reflection requires complete past and future anchors")
    if _COMPILED_MERGE_VALUES is None:
        import torch

        _COMPILED_MERGE_VALUES = torch.compile(_merge_values)
    past_factors = (
        past_history.factors
        if leaf_index is None
        else {order: value[leaf_index] for order, value in past_history.factors.items()}
    )
    future_factors = (
        future_history.factors
        if leaf_index is None
        else {order: value[leaf_index] for order, value in future_history.factors.items()}
    )
    return _COMPILED_MERGE_VALUES(
        hidden_states,
        gate,
        past_factors,
        future_factors,
        step,
        future_history.anchor_step,
        past_history.anchor_step,
        weight,
    )


def discover_flux_taylor_sites(transformer: Any) -> tuple[str, ...]:
    """Return the exact 19x3 double-block plus 38 single-block sites."""

    named_modules = getattr(transformer, "named_modules", None)
    if not callable(named_modules):
        raise HookContractError("FluxTransformer2DModel must expose named_modules()")
    patterns = (
        re.compile(r"^transformer_blocks\.\d+\.(attn|ff|ff_context)$"),
        re.compile(r"^single_transformer_blocks\.\d+\.proj_out$"),
    )
    return tuple(
        name
        for name, _module in named_modules()
        if any(pattern.fullmatch(name) for pattern in patterns)
    )


def validate_full_flux_site_set(sites: Iterable[str]) -> tuple[str, ...]:
    """Reject partial/model-drifted site sets before parity evidence is emitted."""

    result = tuple(sorted(set(sites)))
    double = [site for site in result if site.startswith("transformer_blocks.")]
    single = [site for site in result if site.startswith("single_transformer_blocks.")]
    if len(result) != EXPECTED_FEATURE_SITES or len(double) != 57 or len(single) != 38:
        raise HookContractError(
            "expected 95 FLUX sites (57 double-block, 38 single-block); "
            f"found {len(result)} ({len(double)}, {len(single)})"
        )
    return result


def require_pinned_diffusers() -> tuple[Any, Any]:
    """Load only the validated Diffusers 0.39.0 public hook API."""

    try:
        version = metadata.version("diffusers")
    except metadata.PackageNotFoundError as error:
        raise HookContractError("diffusers==0.39.0 is required for FLUX GPU execution") from error
    if version != "0.39.0":
        raise HookContractError(f"expected diffusers==0.39.0, found {version!r}")
    hooks = importlib.import_module("diffusers.hooks")
    registry = getattr(hooks, "HookRegistry", None)
    model_hook = getattr(hooks, "ModelHook", None)
    if registry is None or model_hook is None:
        raise HookContractError("Diffusers 0.39.0 HookRegistry/ModelHook API is unavailable")
    return registry, model_hook


@dataclass(slots=True)
class HookSession:
    """One all-or-nothing transformer pass."""

    action: Action
    step: int
    injected: Mapping[str, Any]
    reflection_past: Mapping[str, TaylorHistory] | None = None
    fusion_weight: str = "linear"
    reflection_left: int | None = None
    reflection_right: int | None = None
    eager_single_stream_merge: bool = False
    run_speca_probe: bool = False
    diagnostic_only: bool = False
    diagnostic_histories: Mapping[str, Mapping[str, TaylorHistory]] | None = None
    speca_probe_native: bool = False
    staged: dict[str, tuple[int, Any]] = field(default_factory=dict)
    observed: dict[str, Any] = field(default_factory=dict)
    site_metric_terms: dict[
        tuple[str, int, str],
        DeferredTensorMetricTerms,
    ] = field(default_factory=dict)
    site_metrics: tuple[Mapping[str, float | int | str], ...] = ()
    counters: Counter[str] = field(default_factory=Counter)


@dataclass(slots=True)
class RootResidualSession:
    """One transaction around the installed FLUX outer forward path."""

    action: Action
    step: int
    bypass_blocks: bool
    capture_residual: bool
    run_policy_probe: bool
    commit_policy_reference: bool
    injected_residual: Any | Callable[[RootResidualSession], Any] | None
    root_hidden_states: Any | None = None
    temb: Any | None = None
    policy_modulated_input: Any | None = None
    policy_relative_l1: float | None = None
    mapped_score: float | None = None
    staged_residual: Any | None = None
    counters: Counter[str] = field(default_factory=Counter)


def _read_argument(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    name: str,
    position: int,
) -> Any:
    """Read a positional-or-keyword module argument without signature guessing."""

    if name in kwargs:
        return kwargs[name]
    if position < len(args):
        return args[position]
    raise HookContractError(f"hooked module call is missing argument {name!r}")


def _replace_argument(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    name: str,
    position: int,
    value: Any,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Replace one positional-or-keyword module argument."""

    updated_kwargs = dict(kwargs)
    if name in updated_kwargs:
        updated_kwargs[name] = value
        return args, updated_kwargs
    if position >= len(args):
        raise HookContractError(f"hooked module call is missing argument {name!r}")
    updated_args = list(args)
    updated_args[position] = value
    return tuple(updated_args), updated_kwargs


class FluxRootResidualHookBank:
    """Reuse FLUX block-stack residuals while retaining native outer projection.

    The historical aggregate cache methods skip the 19 double-stream and 38
    single-stream blocks, but they still recompute the current step's
    ``x_embedder``, time/text embedding, ``norm_out``, and ``proj_out``.  This
    hook bank reproduces exactly that boundary against installed Diffusers
    0.39 without copying its transformer source.
    """

    def __init__(
        self,
        transformer: Any,
        *,
        method: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        hook_registry_cls: Any | None = None,
        model_hook_cls: Any | None = None,
    ) -> None:
        self.transformer = transformer
        self.session: RootResidualSession | None = None
        self.execution_counts: Counter[str] = Counter()
        self._registries: list[Any] = []
        self.method = method
        self.parameters = dict(parameters or {})
        self.previous_modulated_input: Any | None = None
        self.sencache_reference_modulated_input: Any | None = None
        self.double_blocks = tuple(transformer.transformer_blocks)
        self.single_blocks = tuple(transformer.single_transformer_blocks)
        if not self.double_blocks or not self.single_blocks:
            raise HookContractError("FLUX root residual path requires both block stacks")
        if hook_registry_cls is None or model_hook_cls is None:
            hook_registry_cls, model_hook_cls = require_pinned_diffusers()
        self._install(hook_registry_cls, model_hook_cls)

    def _install(self, registry_cls: Any, model_hook_cls: Any) -> None:
        # Diffusers can keep hook objects in cycles after uninstall. Only the
        # caller owns the bank and its generation-local device allocations.
        bank = weakref.proxy(self)

        class CaptureRootHook(model_hook_cls):
            """Capture the output of the native input projection."""

            _is_stateful = True

            def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
                del module
                output = self.fn_ref.original_forward(*args, **kwargs)
                session = bank._require_session()
                # The installed FLUX forward replaces, rather than mutates,
                # this tensor while traversing the block stacks. Retain the
                # immutable input allocation instead of cloning 24 MiB.
                session.root_hidden_states = detach_tree(output)
                session.counters["root_projection_original_forward"] += 1
                return output

            def reset_state(self, module: Any) -> None:
                del module
                bank.reset()

        class CaptureTembHook(model_hook_cls):
            """Capture the current denoising step embedding."""

            _is_stateful = True

            def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
                del module
                output = self.fn_ref.original_forward(*args, **kwargs)
                session = bank._require_session()
                session.temb = detach_tree(output)
                session.counters["temb_original_forward"] += 1
                return output

            def reset_state(self, module: Any) -> None:
                del module
                bank.reset()

        class BlockHook(model_hook_cls):
            """Call a native FLUX block or pass both streams through unchanged."""

            _is_stateful = True

            def __init__(self, stack: str, index: int) -> None:
                super().__init__()
                self.stack = stack
                self.index = index

            def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
                session = bank._require_session()
                if self.stack == "double" and self.index == 0 and session.run_policy_probe:
                    bank._probe_policy(module, session)
                if not session.bypass_blocks:
                    session.counters[f"{self.stack}_block_original_forward"] += 1
                    return self.fn_ref.original_forward(*args, **kwargs)
                hidden_states = _read_argument(args, kwargs, name="hidden_states", position=0)
                encoder_hidden_states = _read_argument(
                    args, kwargs, name="encoder_hidden_states", position=1
                )
                session.counters[f"{self.stack}_block_bypass"] += 1
                return encoder_hidden_states, hidden_states

            def reset_state(self, module: Any) -> None:
                del module
                bank.reset()

        class ProjectResidualHook(model_hook_cls):
            """Inject/capture the image-stream residual at ``norm_out``."""

            _is_stateful = True

            def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
                del module
                session = bank._require_session()
                if session.root_hidden_states is None:
                    raise HookContractError("norm_out ran before x_embedder capture")
                hidden_states = _read_argument(args, kwargs, name="hidden_states", position=0)
                if session.bypass_blocks:
                    if session.injected_residual is None:
                        raise HookContractError("block bypass requires an injected residual")
                    injected = session.injected_residual
                    if callable(injected):
                        injected = injected(session)
                    if injected is None:
                        raise HookContractError("root residual factory returned no residual")
                    hidden_states = session.root_hidden_states + injected
                    if session.capture_residual:
                        # The frozen aggregate endpoint commits the effective
                        # BF16 residual after the root add/subtract round trip,
                        # not the pre-add interpolation tensor.
                        session.staged_residual = detach_tree(
                            hidden_states - session.root_hidden_states
                        )
                        session.counters["endpoint_effective_residual_captured"] += 1
                    args, kwargs = _replace_argument(
                        args,
                        kwargs,
                        name="hidden_states",
                        position=0,
                        value=hidden_states,
                    )
                    session.counters["root_residual_injected"] += 1
                elif session.capture_residual:
                    session.staged_residual = detach_tree(
                        hidden_states - session.root_hidden_states
                    )
                    session.counters["root_residual_captured"] += 1
                session.counters["norm_out_original_forward"] += 1
                return self.fn_ref.original_forward(*args, **kwargs)

            def reset_state(self, module: Any) -> None:
                del module
                bank.reset()

        planned = [
            (
                registry_cls.check_if_exists_or_initialize(self.transformer.x_embedder),
                CaptureRootHook(),
            ),
            (
                registry_cls.check_if_exists_or_initialize(self.transformer.time_text_embed),
                CaptureTembHook(),
            ),
        ]
        planned.extend(
            (
                registry_cls.check_if_exists_or_initialize(block),
                BlockHook("double", index),
            )
            for index, block in enumerate(self.double_blocks)
        )
        planned.extend(
            (
                registry_cls.check_if_exists_or_initialize(block),
                BlockHook("single", index),
            )
            for index, block in enumerate(self.single_blocks)
        )
        planned.append(
            (
                registry_cls.check_if_exists_or_initialize(self.transformer.norm_out),
                ProjectResidualHook(),
            )
        )
        try:
            for registry, hook in planned:
                get_hook = getattr(registry, "get_hook", None)
                if callable(get_hook) and get_hook(ROOT_HOOK_NAME) is not None:
                    raise HookContractError(f"{ROOT_HOOK_NAME} is already installed")
                registry.register_hook(hook, ROOT_HOOK_NAME)
                self._registries.append(registry)
        except BaseException:
            self.remove()
            raise

    def _probe_policy(self, first_block: Any, session: RootResidualSession) -> None:
        """Recompute the cheap Tea/Sen/D2 proxy on the current trajectory."""

        if self.method not in {"teacache", "sencache", "d2cache"}:
            raise HookContractError(f"{self.method!r} has no FLUX policy probe")
        if session.root_hidden_states is None or session.temb is None:
            raise HookContractError("policy probe ran before root/temb capture")
        modulated = first_block.norm1(
            session.root_hidden_states,
            emb=session.temb,
        )[0]
        session.policy_modulated_input = detach_tree(modulated)
        reference = (
            self.sencache_reference_modulated_input
            if self.method == "sencache"
            else self.previous_modulated_input
        )
        if reference is not None:
            if self.method == "d2cache" and hasattr(reference, "to"):
                # D2 keeps its read-only policy reference on the host between
                # probes so it does not cross the much larger Taylor replay
                # peak. Restore exact BF16 bytes only for this L1 comparison.
                reference = reference.to(modulated.device)
            denominator = abs(reference).mean()
            if hasattr(denominator, "clamp_min"):
                denominator = denominator.clamp_min(1e-12)
            else:
                denominator = max(float(denominator), 1e-12)
            relative = abs(modulated - reference).mean() / denominator
            value = (
                float(relative.detach().float().item())
                if hasattr(relative, "detach")
                else float(relative)
            )
            if not math.isfinite(value) or value < 0.0:
                raise HookContractError("FLUX policy proxy must be finite and non-negative")
            session.policy_relative_l1 = value
            if self.method == "d2cache":
                coefficients = self.parameters.get("score_polynomial")
                if not isinstance(coefficients, (list, tuple)) or not coefficients:
                    raise HookContractError("D2Cache requires an explicit score_polynomial")
                score = 0.0
                for coefficient in coefficients:
                    score = score * value + float(coefficient)
                if not math.isfinite(score):
                    raise HookContractError("D2Cache score polynomial is non-finite")
                session.mapped_score = score
        session.counters["policy_probe"] += 1

    def _require_session(self) -> RootResidualSession:
        if self.session is None:
            raise HookContractError("FLUX root residual hook ran outside a transaction")
        return self.session

    @contextmanager
    def transaction(
        self,
        action: Action,
        step: int,
        *,
        bypass_blocks: bool,
        capture_residual: bool,
        run_policy_probe: bool = False,
        commit_policy_reference: bool = False,
        injected_residual: Any | Callable[[RootResidualSession], Any] | None = None,
    ) -> Any:
        """Execute one fail-closed root-residual transformer transaction."""

        if self.session is not None:
            raise HookContractError("nested FLUX root residual transactions are forbidden")
        if bypass_blocks != (injected_residual is not None):
            raise HookContractError("block bypass and injected residual must be enabled together")
        session = RootResidualSession(
            action=action,
            step=step,
            bypass_blocks=bypass_blocks,
            capture_residual=capture_residual,
            run_policy_probe=run_policy_probe,
            commit_policy_reference=commit_policy_reference,
            injected_residual=injected_residual,
        )
        self.session = session
        try:
            yield session
            if session.root_hidden_states is None or session.temb is None:
                raise HookContractError("incomplete FLUX outer-path capture")
            if capture_residual and session.staged_residual is None:
                raise HookContractError("FULL/reflection pass did not capture root residual")
            if run_policy_probe and session.policy_modulated_input is None:
                raise HookContractError("primary step did not execute the FLUX policy probe")
            expected_blocks = len(self.double_blocks) + len(self.single_blocks)
            observed_blocks = sum(
                count
                for name, count in session.counters.items()
                if name.endswith("_block_bypass") or name.endswith("_block_original_forward")
            )
            if observed_blocks != expected_blocks:
                raise HookContractError(
                    f"incomplete FLUX block pass: expected {expected_blocks}, "
                    f"observed {observed_blocks}"
                )
            if run_policy_probe:
                if self.method in {"teacache", "d2cache"}:
                    reference = detach_tree(session.policy_modulated_input)
                    self.previous_modulated_input = (
                        reference.to("cpu")
                        if self.method == "d2cache" and hasattr(reference, "to")
                        else reference
                    )
                elif self.method == "sencache" and commit_policy_reference:
                    self.sencache_reference_modulated_input = detach_tree(
                        session.policy_modulated_input
                    )
            self.execution_counts.update(session.counters)
            self.execution_counts[f"transaction_{action.value}"] += 1
        except Exception:
            self.execution_counts["failed_transaction"] += 1
            raise
        finally:
            self.session = None

    def reset(self) -> None:
        """Discard generation-local counters and any active transaction."""

        self.execution_counts.clear()
        self._clear_generation_state()

    def _clear_generation_state(self) -> None:
        """Drop references to cached policy inputs and any active transaction."""
        self.previous_modulated_input = None
        self.sencache_reference_modulated_input = None
        self.session = None

    def replace_policy_endpoint(self, modulated_input: Any | None) -> None:
        """Commit only the reflected endpoint's cheap policy state."""

        if self.method not in {"teacache", "sencache", "d2cache"}:
            return
        if modulated_input is None:
            raise HookContractError("reflected endpoint has no policy input")
        if self.method == "sencache":
            self.sencache_reference_modulated_input = detach_tree(modulated_input)
        else:
            reference = detach_tree(modulated_input)
            self.previous_modulated_input = (
                reference.to("cpu")
                if self.method == "d2cache" and hasattr(reference, "to")
                else reference
            )

    def remove(self) -> None:
        """Remove only the root-residual hooks installed by this bank."""

        # Release tensors even if a registry fails to restore its forward.
        self._clear_generation_state()
        while self._registries:
            self._registries[-1].remove_hook(ROOT_HOOK_NAME, recurse=False)
            self._registries.pop()


class FluxTaylorHookBank:
    """Install skip-capable, transactional hooks on a pinned FLUX transformer."""

    def __init__(
        self,
        transformer: Any,
        *,
        max_order: int = 2,
        strict_95_sites: bool = True,
        hook_registry_cls: Any | None = None,
        model_hook_cls: Any | None = None,
    ) -> None:
        sites = discover_flux_taylor_sites(transformer)
        self.feature_sites = (
            validate_full_flux_site_set(sites) if strict_95_sites else tuple(sorted(set(sites)))
        )
        if not self.feature_sites:
            raise HookContractError("no FLUX Taylor sites were discovered")
        self.transformer = transformer
        self.histories = {site: TaylorHistory(max_order=max_order) for site in self.feature_sites}
        self.double_blocks = tuple(getattr(transformer, "transformer_blocks", ()))
        self.single_blocks = tuple(getattr(transformer, "single_transformer_blocks", ()))
        if bool(self.double_blocks) != bool(self.single_blocks):
            raise HookContractError("FLUX Taylor block bypass requires both block stacks")
        self.block_bypass_enabled = bool(self.double_blocks)
        self.session: HookSession | None = None
        self.execution_counts: Counter[str] = Counter()
        self._registries: list[Any] = []
        if hook_registry_cls is None or model_hook_cls is None:
            hook_registry_cls, model_hook_cls = require_pinned_diffusers()
        self._install(hook_registry_cls, model_hook_cls)

    def _install(self, registry_cls: Any, model_hook_cls: Any) -> None:
        # Diffusers can keep hook objects in cycles after uninstall. Only the
        # caller owns the bank and its generation-local device allocations.
        bank = weakref.proxy(self)

        class FeatureHook(model_hook_cls):
            """Return predicted/injected output before original_forward on skips."""

            _is_stateful = True

            def __init__(self, site: str) -> None:
                super().__init__()
                self.site = site

            def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
                del module
                session = bank._require_session()
                if session.speca_probe_native:
                    return self.fn_ref.original_forward(*args, **kwargs)
                if session.action is Action.FULL:
                    output = self.fn_ref.original_forward(*args, **kwargs)
                    if not session.diagnostic_only:
                        session.staged[self.site] = bank.histories[self.site].stage(
                            session.step, output
                        )
                    if session.diagnostic_histories is not None:
                        past_history = session.diagnostic_histories["past_anchor"][self.site]
                        oracle_pending = past_history.stage(session.step, output)
                        oracle_factors = oracle_pending[1]
                        state_factors = {
                            "provisional_full": session.diagnostic_histories[
                                "provisional_full"
                            ][self.site].factors,
                            "canonical_reconciled": session.diagnostic_histories[
                                "canonical_reconciled"
                            ][self.site].factors,
                            "replay_conditioned_oracle": oracle_factors,
                        }
                        for order in SITE_METRIC_ORDERS:
                            for entry in SITE_METRICS_COMPARISONS:
                                key = (entry["comparison"], order, self.site)
                                if key in session.site_metric_terms:
                                    raise HookContractError(
                                        "endpoint diagnostic executed "
                                        f"{entry['comparison']!r}, order {order}, "
                                        f"site {self.site!r} twice"
                                    )
                                session.site_metric_terms[key] = (
                                    deferred_tensor_metric_terms(
                                        state_factors[entry["reference_state"]][order],
                                        state_factors[entry["candidate_state"]][order],
                                    )
                                )
                    # Coverage needs only the site key. Retaining a second
                    # tensor copy here costs several GiB on FLUX.1-dev.
                    session.observed[self.site] = None
                    session.counters["feature_original_forward"] += 1
                    return output
                if session.reflection_past is not None:
                    if session.reflection_left is None or session.reflection_right is None:
                        raise HookContractError("reflection transaction has no closed interval")
                    output = fuse_closed_window(
                        session.reflection_past[self.site].predict(session.step),
                        bank.histories[self.site].predict(session.step),
                        mode=session.fusion_weight,
                        step=session.step,
                        left=session.reflection_left,
                        right=session.reflection_right,
                        order=bank.histories[self.site].max_order,
                    )
                    # Only the closing replay step rebuilds the future anchor.
                    # Intermediate steps need coverage keys, not a retained
                    # 95-site output bank.
                    session.observed[self.site] = (
                        output if session.step == session.reflection_right else None
                    )
                    session.counters["feature_bypass"] += 1
                    return output
                if session.action is Action.PREDICT and not session.injected:
                    output = bank.histories[self.site].predict(session.step)
                    session.observed[self.site] = None
                    session.counters["feature_bypass"] += 1
                    return output
                if self.site not in session.injected:
                    raise HookContractError(f"fused reflection is missing {self.site!r}")
                output = session.injected[self.site]
                session.observed[self.site] = None
                session.counters["feature_bypass"] += 1
                return output

            def reset_state(self, module: Any) -> None:
                del module
                bank.reset()

        class InactiveHook(model_hook_cls):
            """Bypass attention/MLP branches subsumed by predicted proj_out."""

            _is_stateful = True

            def __init__(self, site: str) -> None:
                super().__init__()
                self.site = site

            def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
                del module
                session = bank._require_session()
                if session.speca_probe_native:
                    return self.fn_ref.original_forward(*args, **kwargs)
                if session.action is Action.FULL:
                    output = self.fn_ref.original_forward(*args, **kwargs)
                    session.counters["inactive_original_forward"] += 1
                    return output
                hidden_states = _read_argument(
                    args,
                    kwargs,
                    name="hidden_states" if self.site.endswith(".attn") else "input",
                    position=0,
                )
                session.counters["inactive_bypass"] += 1
                # The downstream proj_out hook ignores its input and returns
                # the predicted feature. Empty channel views preserve the
                # batch/sequence dimensions without retaining zero templates.
                return hidden_states[..., :0]

            def reset_state(self, module: Any) -> None:
                del module
                bank.reset()

        class BlockHook(model_hook_cls):
            """Run native FULL blocks or the fused frozen Taylor cache boundary."""

            _is_stateful = True

            def __init__(self, stack: str, index: int) -> None:
                super().__init__()
                self.stack = stack
                self.index = index

            def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
                session = bank._require_session()
                if session.action is Action.FULL:
                    session.counters[f"{self.stack}_block_original_forward"] += 1
                    return self.fn_ref.original_forward(*args, **kwargs)
                hidden_states = _read_argument(
                    args,
                    kwargs,
                    name="hidden_states",
                    position=0,
                )
                encoder_hidden_states = _read_argument(
                    args,
                    kwargs,
                    name="encoder_hidden_states",
                    position=1,
                )
                temb = _read_argument(args, kwargs, name="temb", position=2)
                session.counters[f"{self.stack}_block_bypass"] += 1
                if self.stack == "double":
                    return bank._predict_double_block(
                        module,
                        self.index,
                        hidden_states,
                        encoder_hidden_states,
                        temb,
                        session,
                    )
                if session.run_speca_probe and self.index == 37:
                    # The frozen SpeCa policy evaluates one real tail block at
                    # each ``speca_predict`` decision, then discards its output
                    # after computing the error signal. The replayed schedule
                    # needs the same compute/memory boundary but not the score.
                    session.speca_probe_native = True
                    try:
                        self.fn_ref.original_forward(*args, **kwargs)
                    finally:
                        session.speca_probe_native = False
                    session.counters["speca_probe_checks"] += 1
                return bank._predict_single_block(
                    module,
                    self.index,
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    session,
                )

            def reset_state(self, module: Any) -> None:
                del module
                bank.reset()

        get_submodule = getattr(self.transformer, "get_submodule", None)
        if not callable(get_submodule):
            raise HookContractError("FluxTransformer2DModel must expose get_submodule()")
        planned: list[tuple[Any, Any]] = []
        inactive_sites: list[str] = []
        for site in self.feature_sites:
            registry = registry_cls.check_if_exists_or_initialize(get_submodule(site))
            planned.append((registry, FeatureHook(site)))
            if site.endswith(".proj_out"):
                prefix = site.removesuffix(".proj_out")
                for suffix in ("attn", "proj_mlp"):
                    inactive = f"{prefix}.{suffix}"
                    inactive_sites.append(inactive)
                    inactive_registry = registry_cls.check_if_exists_or_initialize(
                        get_submodule(inactive)
                    )
                    planned.append((inactive_registry, InactiveHook(inactive)))
        if self.block_bypass_enabled:
            planned.extend(
                (
                    registry_cls.check_if_exists_or_initialize(block),
                    BlockHook("double", index),
                )
                for index, block in enumerate(self.double_blocks)
            )
            planned.extend(
                (
                    registry_cls.check_if_exists_or_initialize(block),
                    BlockHook("single", index),
                )
                for index, block in enumerate(self.single_blocks)
            )
        self.inactive_sites = tuple(sorted(inactive_sites))
        if (
            len(self.feature_sites) == EXPECTED_FEATURE_SITES
            and len(self.inactive_sites) != EXPECTED_INACTIVE_SITES
        ):
            raise HookContractError("expected 76 inactive single-block bypass sites")
        try:
            for registry, hook in planned:
                get_hook = getattr(registry, "get_hook", None)
                if callable(get_hook) and get_hook(HOOK_NAME) is not None:
                    raise HookContractError(f"{HOOK_NAME} is already installed")
                registry.register_hook(hook, HOOK_NAME)
                self._registries.append(registry)
        except BaseException:
            self.remove()
            raise

    def _require_session(self) -> HookSession:
        if self.session is None:
            raise HookContractError("FLUX Taylor hook ran outside a transaction")
        return self.session

    def needs_flops_compile_warmup(self) -> bool:
        """Return whether the active cached path has an uninitialized kernel.

        The historical FLOPs path enters calflops only after the corresponding
        Taylor kernel exists. Compiling for the first time while calflops owns
        temporary module hooks can re-enter TorchInductor registration.
        """

        session = self._require_session()
        if session.action is not Action.PREDICT:
            return False
        if session.reflection_past is not None:
            return _COMPILED_MERGE_VALUES is None
        return _COMPILED_COMPUTE_VALUES is None

    def _apply_cached_site(
        self,
        *,
        site: str,
        hidden_states: Any,
        gate: Any,
        session: HookSession,
        leaf_index: int | None = None,
    ) -> tuple[Any, Any | None]:
        """Apply one frozen feature cache at the historical compiled boundary."""

        if session.reflection_past is not None:
            if session.reflection_left is None or session.reflection_right is None:
                raise HookContractError("reflection transaction has no closed interval")
            weight = future_weight(
                session.fusion_weight,
                step=session.step,
                left=session.reflection_left,
                right=session.reflection_right,
                order=self.histories[site].max_order,
            )
            past_history = session.reflection_past[site]
            future_history = self.histories[site]
            if session.eager_single_stream_merge and site.startswith(
                "single_transformer_blocks."
            ):
                # The frozen fork's one global compiled merge function
                # exhausted its graph cache after the first reflected window
                # for aggregate-cache arms. Its single-stream calls then ran
                # this exact eager boundary. Make that historical behavior
                # deterministic instead of depending on Dynamo heuristics.
                past_factors = past_history.factors
                future_factors = future_history.factors
                if leaf_index is not None:
                    past_factors = {
                        order: value[leaf_index] for order, value in past_factors.items()
                    }
                    future_factors = {
                        order: value[leaf_index] for order, value in future_factors.items()
                    }
                updated, merged = _merge_values(
                    hidden_states,
                    gate,
                    past_factors,
                    future_factors,
                    session.step,
                    future_history.anchor_step,
                    past_history.anchor_step,
                    weight,
                )
                session.counters["single_stream_eager_merge"] += 1
            else:
                updated, merged = _compiled_merge_values(
                    hidden_states,
                    gate,
                    past_history,
                    future_history,
                    step=session.step,
                    weight=weight,
                    leaf_index=leaf_index,
                )
            return updated, merged
        if session.injected:
            value = session.injected[site]
            if leaf_index is not None:
                value = value[leaf_index]
            # This compatibility branch is used only by dependency-light fake
            # tests. Real reflection transactions pass both Taylor histories
            # so prediction, fusion, gate, and residual add share one kernel.
            return hidden_states + gate * value, value
        return (
            _compiled_compute_values(
                hidden_states,
                gate,
                self.histories[site],
                session.step,
                leaf_index=leaf_index,
            ),
            None,
        )

    def _predict_double_block(
        self,
        block: Any,
        index: int,
        hidden_states: Any,
        encoder_hidden_states: Any,
        temb: Any,
        session: HookSession,
    ) -> tuple[Any, Any]:
        """Reproduce one frozen double-stream cached forward."""

        import torch

        _norm_hidden, gate_msa, _shift_mlp, _scale_mlp, gate_mlp = block.norm1(
            hidden_states,
            emb=temb,
        )
        (
            _norm_context,
            context_gate_msa,
            _context_shift_mlp,
            _context_scale_mlp,
            context_gate_mlp,
        ) = block.norm1_context(encoder_hidden_states, emb=temb)
        prefix = f"transformer_blocks.{index}"
        attention_site = f"{prefix}.attn"
        feed_forward_site = f"{prefix}.ff"
        context_feed_forward_site = f"{prefix}.ff_context"
        hidden_states, merged_attention = self._apply_cached_site(
            site=attention_site,
            hidden_states=hidden_states,
            gate=gate_msa.unsqueeze(1),
            session=session,
            leaf_index=0,
        )
        hidden_states, merged_feed_forward = self._apply_cached_site(
            site=feed_forward_site,
            hidden_states=hidden_states,
            gate=gate_mlp.unsqueeze(1),
            session=session,
        )
        encoder_hidden_states, merged_context_attention = self._apply_cached_site(
            site=attention_site,
            hidden_states=encoder_hidden_states,
            gate=context_gate_msa.unsqueeze(1),
            session=session,
            leaf_index=1,
        )
        encoder_hidden_states, merged_context_feed_forward = self._apply_cached_site(
            site=context_feed_forward_site,
            hidden_states=encoder_hidden_states,
            gate=context_gate_mlp.unsqueeze(1),
            session=session,
        )
        retain_reflection_output = (
            session.reflection_past is None
            or session.step == session.reflection_right
        )
        session.observed[attention_site] = (
            (merged_attention, merged_context_attention)
            if retain_reflection_output
            else None
        )
        session.observed[feed_forward_site] = (
            merged_feed_forward if retain_reflection_output else None
        )
        session.observed[context_feed_forward_site] = (
            merged_context_feed_forward if retain_reflection_output else None
        )
        session.counters["feature_bypass"] += 3
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        return encoder_hidden_states, hidden_states

    def _predict_single_block(
        self,
        block: Any,
        index: int,
        hidden_states: Any,
        encoder_hidden_states: Any,
        temb: Any,
        session: HookSession,
    ) -> tuple[Any, Any]:
        """Reproduce one frozen single-stream cached forward."""

        import torch

        text_sequence_length = encoder_hidden_states.shape[1]
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        _norm_hidden, gate = block.norm(hidden_states, emb=temb)
        site = f"single_transformer_blocks.{index}.proj_out"
        hidden_states, merged = self._apply_cached_site(
            site=site,
            hidden_states=hidden_states,
            gate=gate.unsqueeze(1),
            session=session,
        )
        session.observed[site] = (
            merged
            if session.reflection_past is None
            or session.step == session.reflection_right
            else None
        )
        session.counters["feature_bypass"] += 1
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        encoder_hidden_states = hidden_states[:, :text_sequence_length]
        hidden_states = hidden_states[:, text_sequence_length:]
        return encoder_hidden_states, hidden_states

    @contextmanager
    def transaction(
        self,
        action: Action,
        step: int,
        *,
        injected: Mapping[str, Any] | None = None,
        reflection_past: Mapping[str, TaylorHistory] | None = None,
        fusion_weight: str = "linear",
        reflection_left: int | None = None,
        reflection_right: int | None = None,
        eager_single_stream_merge: bool = False,
        run_speca_probe: bool = False,
        diagnostic_only: bool = False,
        diagnostic_histories: Mapping[str, Mapping[str, TaylorHistory]] | None = None,
    ) -> Any:
        """Commit FULL anchors only after every selected site succeeds."""

        validate_fusion_weight(fusion_weight)
        if self.session is not None:
            raise HookContractError("nested FLUX Taylor transactions are forbidden")
        if action is Action.REUSE:
            raise HookContractError("Taylor site hooks do not own the REUSE primary path")
        if diagnostic_only and action is not Action.FULL:
            raise HookContractError("diagnostic-only Taylor transactions must be FULL")
        if diagnostic_histories is not None:
            if action is not Action.FULL:
                raise HookContractError("endpoint site diagnostics require a FULL transaction")
            if len(self.feature_sites) != EXPECTED_FEATURE_SITES:
                raise HookContractError(
                    "endpoint site diagnostics require exactly 95 canonical sites"
                )
            if set(diagnostic_histories) != {
                "past_anchor",
                "provisional_full",
                "canonical_reconciled",
            }:
                raise HookContractError("endpoint diagnostic state registry drifted")
            for state, histories in diagnostic_histories.items():
                if (
                    len(histories) != EXPECTED_FEATURE_SITES
                    or set(histories) != set(self.feature_sites)
                ):
                    raise HookContractError(
                        f"endpoint diagnostic state {state!r} does not cover 95 sites"
                    )
                for site, history in histories.items():
                    if history.anchor_step is None or 0 not in history.factors:
                        raise HookContractError(
                            f"endpoint diagnostic state {state!r} is incomplete at {site!r}"
                        )
                    if state == "past_anchor":
                        if history.anchor_step >= step:
                            raise HookContractError(
                                f"past endpoint anchor is not before step {step}"
                            )
                    elif (
                        history.anchor_step != step
                        or not set(SITE_METRIC_ORDERS).issubset(history.factors)
                    ):
                        raise HookContractError(
                            f"endpoint state {state!r} lacks order 0/1 at {site!r}"
                        )
        if injected and reflection_past is not None:
            raise HookContractError("reflection cannot use injected values and histories together")
        if reflection_past is not None:
            if action is not Action.PREDICT:
                raise HookContractError("reflection histories are valid only for PREDICT")
            if set(reflection_past) != set(self.feature_sites):
                raise HookContractError("reflection history coverage does not match FLUX sites")
            if reflection_left is None or reflection_right is None:
                raise HookContractError("reflection requires both interval endpoints")
        session = HookSession(
            action=action,
            step=step,
            injected=injected or {},
            reflection_past=reflection_past,
            fusion_weight=fusion_weight,
            reflection_left=reflection_left,
            reflection_right=reflection_right,
            eager_single_stream_merge=eager_single_stream_merge,
            run_speca_probe=run_speca_probe,
            diagnostic_only=diagnostic_only,
            diagnostic_histories=diagnostic_histories,
        )
        self.session = session
        try:
            yield session
            if set(session.observed) != set(self.feature_sites):
                missing = sorted(set(self.feature_sites) - set(session.observed))
                raise HookContractError(f"incomplete FLUX feature pass; missing {missing[:3]}")
            if diagnostic_histories is not None:
                try:
                    session.site_metrics = finalize_site_metrics(
                        session.site_metric_terms,
                        expected_sites=self.feature_sites,
                        expected_count=EXPECTED_FEATURE_SITES,
                    )
                except ValueError as error:
                    raise HookContractError(
                        f"invalid endpoint site diagnostics: {error}"
                    ) from error
            if action is Action.FULL:
                if diagnostic_only:
                    if session.staged:
                        raise HookContractError("diagnostic FULL unexpectedly staged Taylor state")
                else:
                    if set(session.staged) != set(self.feature_sites):
                        raise HookContractError("FULL pass did not stage every FLUX feature site")
                    for site, pending in session.staged.items():
                        self.histories[site].commit(pending)
            self.execution_counts.update(session.counters)
            self.execution_counts[f"transaction_{action.value}"] += 1
        except Exception:
            self.execution_counts["failed_transaction"] += 1
            raise
        finally:
            # Diagnostic histories alias existing anchors. Release those raw
            # references and all bounded device scalars immediately after the
            # single batched transfer has produced JSON-safe rows.
            session.diagnostic_histories = None
            session.site_metric_terms.clear()
            self.session = None

    def reset(self) -> None:
        """Discard generation-local feature state and counters."""

        self.execution_counts.clear()
        self._clear_generation_state()

    def _clear_generation_state(self) -> None:
        """Release the feature factors while preserving completed call counts."""
        for history in self.histories.values():
            history.anchor_step = None
            history.factors.clear()
        self.session = None

    def remove(self) -> None:
        """Remove only hooks installed by this bank."""

        # Release tensors even if a registry fails to restore its forward.
        self._clear_generation_state()
        while self._registries:
            self._registries[-1].remove_hook(HOOK_NAME, recurse=False)
            self._registries.pop()
