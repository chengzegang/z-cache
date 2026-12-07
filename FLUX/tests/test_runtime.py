from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from zcache_flux.runtime import (
    FluxExperimentLoop,
    PrimaryResidualPath,
    _linear_interpolate,
    _requires_root_endpoint_full_refresh,
    _uses_historical_single_stream_fallback,
)
from zcache_flux.taylor import TaylorHistory
from zcache_flux.types import Action, ScheduleTrace, StepDecision


def _schedule(method: str, actions: list[Action]) -> ScheduleTrace:
    return ScheduleTrace(
        method=method,
        decisions=tuple(
            StepDecision(step=step, action=action, reason="test")
            for step, action in enumerate(actions)
        ),
    )


def test_historical_single_stream_fallback_binds_first_reflection_origin() -> None:
    for method in ("magcache", "teacache", "sencache", "d2cache"):
        assert not _uses_historical_single_stream_fallback(method, 0, 0)
        assert _uses_historical_single_stream_fallback(method, 1, 0)
        assert not _uses_historical_single_stream_fallback(method, 1, 1)
    for method in ("full", "taylorseer", "speca_o2"):
        assert not _uses_historical_single_stream_fallback(method, 3, 0)


class FakeRootHookBank:
    """Minimal transaction double for the dependency-light loop tests."""

    def __init__(self) -> None:
        self.current: SimpleNamespace | None = None
        self.execution_counts: Counter[str] = Counter()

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
        injected_residual: np.ndarray | None = None,
    ):
        del commit_policy_reference
        session = SimpleNamespace(
            action=action,
            step=step,
            bypass_blocks=bypass_blocks,
            capture_residual=capture_residual,
            run_policy_probe=run_policy_probe,
            injected_residual=injected_residual,
            staged_residual=None,
            mapped_score=None,
            policy_relative_l1=None,
            policy_modulated_input=np.array([0.0]) if run_policy_probe else None,
        )
        self.current = session
        try:
            yield session
            if capture_residual and session.staged_residual is None:
                raise RuntimeError("test transformer did not stage a residual")
        finally:
            self.current = None

    def replace_policy_endpoint(self, modulated_input: np.ndarray | None) -> None:
        del modulated_input


class FakeTaylorHookBank:
    """One-site Taylor state double for endpoint-refresh lifecycle tests."""

    def __init__(self) -> None:
        self.histories = {"site": TaylorHistory(max_order=1)}
        self.execution_counts: Counter[str] = Counter()

    @contextmanager
    def transaction(
        self,
        action: Action,
        step: int,
        **_kwargs: object,
    ):
        session = SimpleNamespace(observed={})
        yield session
        if action is Action.FULL:
            history = self.histories["site"]
            history.commit(history.stage(step, np.array([float(step)])))


def test_sencache_reuse_skips_heavy_blocks_but_runs_outer_transformer() -> None:
    outer_calls: list[int] = []
    heavy_calls: list[int] = []
    root_hooks = FakeRootHookBank()

    def transformer(latent: np.ndarray, step: int) -> np.ndarray:
        outer_calls.append(step)
        assert root_hooks.current is not None
        if root_hooks.current.bypass_blocks:
            return latent + root_hooks.current.injected_residual + 0.01 * step
        heavy_calls.append(step)
        residual = np.array([step + 1.0])
        root_hooks.current.staged_residual = residual
        return latent + residual + 0.01 * step

    def scheduler(output: np.ndarray, step: int, latent: np.ndarray) -> np.ndarray:
        del step
        return latent - 0.1 * output

    schedule = _schedule(
        "sencache",
        [Action.FULL, Action.REUSE, Action.REUSE, Action.FULL],
    )
    loop = FluxExperimentLoop(
        schedule=schedule,
        transformer_call=transformer,
        scheduler_step=scheduler,
        primary=PrimaryResidualPath(method="sencache"),
        hook_bank=None,
        root_hook_bank=root_hooks,
        z_enabled=False,
    )
    result = loop.run(np.array([1.0]))
    assert outer_calls == [0, 1, 2, 3]
    assert heavy_calls == [0, 3]
    assert result.primary_counts == {"FULL": 2, "REUSE": 2, "PREDICT": 0}


def test_root_linear_ablation_closes_every_full_window() -> None:
    root_hooks = FakeRootHookBank()

    def transformer(latent: np.ndarray, step: int) -> np.ndarray:
        assert root_hooks.current is not None
        if root_hooks.current.bypass_blocks:
            if root_hooks.current.capture_residual:
                root_hooks.current.staged_residual = np.array([7.25])
            return latent + root_hooks.current.injected_residual
        residual = np.array([0.5 * step + 1.0])
        root_hooks.current.staged_residual = residual
        return latent + residual

    def scheduler(output: np.ndarray, step: int, latent: np.ndarray) -> np.ndarray:
        del step
        return latent - 0.05 * output

    schedule = _schedule(
        "magcache",
        [
            Action.FULL,
            Action.FULL,
            Action.FULL,
            Action.REUSE,
            Action.REUSE,
            Action.FULL,
            Action.FULL,
        ],
    )
    primary = PrimaryResidualPath(method="magcache")
    loop = FluxExperimentLoop(
        schedule=schedule,
        transformer_call=transformer,
        scheduler_step=scheduler,
        primary=primary,
        hook_bank=None,
        root_hook_bank=root_hooks,
        z_enabled=True,
        reflection_backend="root_residual_linear",
    )
    result = loop.run(np.array([1.0]))
    assert result.reflected_windows == ((2, 5),)
    assert np.isfinite(result.latent).all()
    assert np.array_equal(primary.older, np.array([7.25]))


def test_root_linear_interpolates_raw_anchors_with_exact_endpoints() -> None:
    past = np.array([2.0])
    future = np.array([10.0])
    assert np.array_equal(_linear_interpolate(past, future, 0.0), past)
    assert np.array_equal(_linear_interpolate(past, future, 1.0), future)
    assert np.array_equal(_linear_interpolate(past, future, 0.25), np.array([4.0]))


def test_root_linear_taylor_base_refreshes_replayed_endpoint_with_full() -> None:
    root_hooks = FakeRootHookBank()
    taylor_hooks = FakeTaylorHookBank()
    calls: list[tuple[int, str]] = []

    def transformer(latent: np.ndarray, step: int) -> np.ndarray:
        assert root_hooks.current is not None
        mode = "injected" if root_hooks.current.bypass_blocks else "full"
        calls.append((step, mode))
        if root_hooks.current.bypass_blocks:
            if root_hooks.current.capture_residual:
                root_hooks.current.staged_residual = np.array([float(step + 1)])
            return latent + root_hooks.current.injected_residual
        residual = np.array([float(step + 1)])
        if root_hooks.current.capture_residual:
            root_hooks.current.staged_residual = residual
        return latent + residual

    loop = FluxExperimentLoop(
        schedule=_schedule(
            "taylorseer",
            [
                Action.FULL,
                Action.FULL,
                Action.FULL,
                Action.PREDICT,
                Action.PREDICT,
                Action.FULL,
            ],
        ),
        transformer_call=transformer,
        scheduler_step=lambda output, _step, latent: latent - 0.05 * output,
        primary=PrimaryResidualPath(method="taylorseer"),
        hook_bank=taylor_hooks,
        root_hook_bank=root_hooks,
        z_enabled=True,
        reflection_backend="root_residual_linear",
    )
    result = loop.run(np.array([1.0]))

    assert _requires_root_endpoint_full_refresh("taylorseer", "root_residual_linear")
    assert _requires_root_endpoint_full_refresh("speca_o2", "root_residual_linear")
    assert not _requires_root_endpoint_full_refresh("magcache", "root_residual_linear")
    assert calls[-2:] == [(5, "injected"), (5, "full")]
    assert result.hook_counts["endpoint_refresh_FULL"] == 1
    assert taylor_hooks.histories["site"].anchor_step == 5


def test_d2_prediction_uses_current_online_score() -> None:
    root_hooks = FakeRootHookBank()
    mapped_scores = {0: None, 1: 2.0, 2: 1.0, 3: 0.5}
    injected_residuals: list[np.ndarray] = []

    def transformer(latent: np.ndarray, step: int) -> np.ndarray:
        assert root_hooks.current is not None
        if root_hooks.current.run_policy_probe:
            root_hooks.current.mapped_score = mapped_scores[step]
        if root_hooks.current.bypass_blocks:
            injected = root_hooks.current.injected_residual
            if callable(injected):
                injected = injected(root_hooks.current)
            injected_residuals.append(injected.copy())
            return latent + injected
        residual = np.array([step + 1.0])
        root_hooks.current.staged_residual = residual
        return latent + residual

    def scheduler(output: np.ndarray, step: int, latent: np.ndarray) -> np.ndarray:
        del step
        return latent - 0.1 * output

    loop = FluxExperimentLoop(
        schedule=_schedule(
            "d2cache",
            [Action.FULL, Action.FULL, Action.PREDICT, Action.FULL],
        ),
        transformer_call=transformer,
        scheduler_step=scheduler,
        primary=PrimaryResidualPath(method="d2cache"),
        hook_bank=None,
        root_hook_bank=root_hooks,
        z_enabled=False,
        d2_denominator_epsilon=0.0,
    )
    result = loop.run(np.array([1.0]))
    # FULL residuals 1 and 2 establish delta=1. Current score 1 / prior
    # interval score 2 gives the signed prediction 2 + 0.5 * 1 = 2.5.
    assert np.array_equal(injected_residuals[0], np.array([2.5]))
    assert result.policy_scores == (None, 2.0, 1.0, 0.5)
    assert result.primary_counts == {"FULL": 3, "REUSE": 0, "PREDICT": 1}


def test_policy_trace_fails_closed_on_score_drift() -> None:
    root_hooks = FakeRootHookBank()

    def transformer(latent: np.ndarray, step: int) -> np.ndarray:
        assert root_hooks.current is not None
        root_hooks.current.mapped_score = None if step == 0 else float(step)
        residual = np.array([step + 1.0])
        root_hooks.current.staged_residual = residual
        return latent + residual

    loop = FluxExperimentLoop(
        schedule=_schedule(
            "d2cache",
            [Action.FULL, Action.PREDICT, Action.FULL],
        ),
        transformer_call=transformer,
        scheduler_step=lambda output, _step, latent: latent - 0.1 * output,
        primary=PrimaryResidualPath(method="d2cache"),
        hook_bank=None,
        root_hook_bank=root_hooks,
        z_enabled=False,
        expected_policy_trace=[None, 9.0, 2.0],
    )

    with pytest.raises(RuntimeError, match="policy trace mismatch at step 1"):
        loop.run(np.array([1.0]))
