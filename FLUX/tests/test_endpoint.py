from __future__ import annotations

import hashlib
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from zcache_flux.endpoint import (
    SITE_METRIC_FIELDS,
    SITE_METRIC_ORDERS,
    SITE_METRICS_COMPARISONS,
    SITE_METRICS_SCHEMA,
    deferred_tensor_metric_terms,
    finalize_site_metrics,
    relative_tensor_metrics,
)
from zcache_flux.hooks import EXPECTED_FEATURE_SITES
from zcache_flux.runtime import FluxExperimentLoop, PrimaryResidualPath
from zcache_flux.taylor import TaylorHistory
from zcache_flux.types import Action, MethodConfig, ScheduleTrace, StepDecision

FEATURE_SITES = tuple(
    sorted(
        [
            f"transformer_blocks.{block}.{layer}"
            for block in range(19)
            for layer in ("attn", "ff", "ff_context")
        ]
        + [
            f"single_transformer_blocks.{block}.proj_out"
            for block in range(38)
        ]
    )
)


def _schedule() -> ScheduleTrace:
    actions = (
        Action.FULL,
        Action.FULL,
        Action.PREDICT,
        Action.PREDICT,
        Action.FULL,
    )
    return ScheduleTrace(
        method="taylorseer",
        decisions=tuple(
            StepDecision(step=index, action=action, reason="test")
            for index, action in enumerate(actions)
        ),
    )


class EndpointTaylorHookBank:
    """95-site transaction double for endpoint publication and rollback tests."""

    def __init__(self) -> None:
        self.feature_sites = FEATURE_SITES
        self.histories = {
            site: TaylorHistory(max_order=1) for site in self.feature_sites
        }
        self.execution_counts: Counter[str] = Counter()
        self.session: SimpleNamespace | None = None

    @contextmanager
    def transaction(self, action: Action, step: int, **kwargs: object):
        session = SimpleNamespace(
            action=action,
            step=step,
            reflection_past=kwargs.get("reflection_past"),
            reflection_right=kwargs.get("reflection_right"),
            diagnostic_only=bool(kwargs.get("diagnostic_only", False)),
            diagnostic_histories=kwargs.get("diagnostic_histories"),
            staged={},
            observed={},
            site_metric_terms={},
            site_metrics=(),
        )
        self.session = session
        try:
            yield session
            assert set(session.observed) == set(self.feature_sites)
            if session.diagnostic_histories is not None:
                session.site_metrics = finalize_site_metrics(
                    session.site_metric_terms,
                    expected_sites=self.feature_sites,
                    expected_count=EXPECTED_FEATURE_SITES,
                )
            if action is Action.FULL and not session.diagnostic_only:
                for site in self.feature_sites:
                    self.histories[site].commit(session.staged[site])
            self.execution_counts[f"transaction_{action.value}"] += 1
        finally:
            self.session = None


def _build_loop(
    mode: str,
    trajectory_events: list[dict[str, object]] | None = None,
    *,
    fail_diagnostic: bool = False,
    site_diagnostics: bool = True,
) -> tuple[FluxExperimentLoop, EndpointTaylorHookBank, dict[str, int]]:
    hooks = EndpointTaylorHookBank()
    rng = {"value": 0}

    def transformer(latent: np.ndarray, step: int) -> np.ndarray:
        assert hooks.session is not None
        rng["value"] += 1
        output = np.asarray(latent, dtype=np.float32) + np.float32(step + 1)
        for index, site in enumerate(hooks.feature_sites):
            value = output + np.float32(index / 1000.0)
            if hooks.session.action is Action.FULL and not hooks.session.diagnostic_only:
                hooks.session.staged[site] = hooks.histories[site].stage(step, value)
            if hooks.session.diagnostic_histories is not None:
                if fail_diagnostic and index == 4:
                    raise RuntimeError("diagnostic boom")
                past_history = hooks.session.diagnostic_histories["past_anchor"][site]
                oracle_factors = past_history.stage(step, value)[1]
                state_factors = {
                    "provisional_full": hooks.session.diagnostic_histories[
                        "provisional_full"
                    ][site].factors,
                    "canonical_reconciled": hooks.session.diagnostic_histories[
                        "canonical_reconciled"
                    ][site].factors,
                    "replay_conditioned_oracle": oracle_factors,
                }
                for order in SITE_METRIC_ORDERS:
                    for entry in SITE_METRICS_COMPARISONS:
                        key = (entry["comparison"], order, site)
                        hooks.session.site_metric_terms[key] = deferred_tensor_metric_terms(
                            state_factors[entry["reference_state"]][order],
                            state_factors[entry["candidate_state"]][order],
                        )
            if hooks.session.action is Action.FULL:
                hooks.session.observed[site] = None
            else:
                hooks.session.observed[site] = (
                    value
                    if hooks.session.reflection_past is not None
                    and step == hooks.session.reflection_right
                    else None
                )
        return output

    def scheduler(output: np.ndarray, _step: int, latent: np.ndarray) -> np.ndarray:
        return latent - 0.1 * output

    def get_rng() -> int:
        return rng["value"]

    def set_rng(value: int) -> None:
        rng["value"] = value

    def digest_rng(value: int) -> str:
        return hashlib.sha256(str(value).encode()).hexdigest()

    loop = FluxExperimentLoop(
        schedule=_schedule(),
        transformer_call=transformer,
        scheduler_step=scheduler,
        primary=PrimaryResidualPath(method="taylorseer"),
        hook_bank=hooks,
        root_hook_bank=None,
        z_enabled=True,
        max_order=1,
        fusion_weight="linear",
        reflection_backend="taylorseer_block",
        endpoint_diagnostic=mode,
        endpoint_site_diagnostics=site_diagnostics and mode in {"observe", "refresh"},
        rng_state_getter=get_rng if mode in {"observe", "refresh"} else None,
        rng_state_setter=set_rng if mode in {"observe", "refresh"} else None,
        rng_state_digest=digest_rng if mode in {"observe", "refresh"} else None,
        trajectory_callback=(
            trajectory_events.append if trajectory_events is not None else None
        ),
    )
    return loop, hooks, rng


def _run(
    mode: str,
    trajectory_events: list[dict[str, object]] | None = None,
) -> tuple[object, dict[str, int]]:
    loop, hooks, _rng = _build_loop(mode, trajectory_events)
    result = loop.run(np.array([1.0]))
    return result, dict(hooks.execution_counts)


def test_relative_tensor_metrics_are_reference_normalized() -> None:
    metrics = relative_tensor_metrics(
        (np.array([3.0, 4.0]), np.array([0.0])),
        (np.array([6.0, 8.0]), np.array([0.0])),
    )
    assert metrics["element_count"] == 3
    assert metrics["relative_l1"] == pytest.approx(1.0)
    assert metrics["relative_l2"] == pytest.approx(1.0)
    assert metrics["cosine"] == pytest.approx(1.0)
    assert metrics["max_abs"] == pytest.approx(4.0)


def test_v2_site_finalizer_accepts_registered_string_metadata() -> None:
    terms = {
        (entry["comparison"], order, site): deferred_tensor_metric_terms(
            np.array([1.0], dtype=np.float32),
            np.array([2.0], dtype=np.float32),
        )
        for entry in SITE_METRICS_COMPARISONS
        for order in SITE_METRIC_ORDERS
        for site in FEATURE_SITES
    }

    rows = finalize_site_metrics(
        terms,
        expected_sites=FEATURE_SITES,
        expected_count=EXPECTED_FEATURE_SITES,
    )

    assert len(rows) == 570
    assert rows[0]["comparison"] == SITE_METRICS_COMPARISONS[0]["comparison"]
    assert isinstance(rows[0]["reference_state"], str)
    assert isinstance(rows[0]["candidate_state"], str)
    assert isinstance(rows[0]["block_type"], str)
    assert isinstance(rows[0]["layer"], str)


def test_endpoint_observer_is_noninterventional_and_restores_rng() -> None:
    standard, standard_hook_counts = _run("off")
    observed, observed_hook_counts = _run("observe")

    assert np.array_equal(standard.latent, observed.latent)
    assert standard.primary_counts == observed.primary_counts
    assert standard.reflected_windows == observed.reflected_windows == ((1, 4),)
    assert standard.scheduler_calls == observed.scheduler_calls == 8
    assert standard_hook_counts == observed_hook_counts
    assert standard.endpoint_records == ()
    assert observed.endpoint_observe_full_calls == 1
    assert observed.endpoint_refresh_full_calls == 0
    assert len(observed.endpoint_records) == 1
    record = observed.endpoint_records[0]
    assert record["schema_version"] == 3
    assert record["rng_restored_exact"] is True
    assert record["rng_before_sha256"] == record["rng_restored_sha256"]
    assert record["provisional_vs_replayed_latent"]["relative_l2"] >= 0
    assert record["reflected_vs_oracle_output"]["element_count"] == 1
    assert record["site_metrics_schema"] == SITE_METRICS_SCHEMA
    assert record["site_metrics_comparisons"] == [
        dict(entry) for entry in SITE_METRICS_COMPARISONS
    ]
    assert record["site_metrics_orders"] == list(SITE_METRIC_ORDERS)
    assert len(record["site_metrics"]) == (
        EXPECTED_FEATURE_SITES
        * len(SITE_METRIC_ORDERS)
        * len(SITE_METRICS_COMPARISONS)
    )
    assert all(tuple(row) == SITE_METRIC_FIELDS for row in record["site_metrics"])
    assert all(
        np.isfinite(float(value))
        for row in record["site_metrics"]
        for key, value in row.items()
        if key
        in {
            "order",
            "block_index",
            "element_count",
            "relative_l1",
            "relative_l2",
            "cosine",
            "max_abs",
            "norm",
        }
    )
    grouped = Counter(
        (row["comparison"], row["order"]) for row in record["site_metrics"]
    )
    assert set(grouped.values()) == {EXPECTED_FEATURE_SITES}
    double_row = next(
        row
        for row in record["site_metrics"]
        if row["site"] == "transformer_blocks.3.ff_context"
    )
    assert (
        double_row["block_type"],
        double_row["block_index"],
        double_row["layer"],
    ) == ("double", 3, "ff_context")
    single_row = next(
        row
        for row in record["site_metrics"]
        if row["site"] == "single_transformer_blocks.7.proj_out"
    )
    assert (
        single_row["block_type"],
        single_row["block_index"],
        single_row["layer"],
    ) == ("single", 7, "proj_out")


def test_endpoint_refresh_publishes_oracle_without_advancing_scheduler() -> None:
    refreshed, refreshed_hook_counts = _run("refresh")

    assert refreshed.reflected_windows == ((1, 4),)
    assert refreshed.scheduler_calls == 8
    assert refreshed.endpoint_observe_full_calls == 0
    assert refreshed.endpoint_refresh_full_calls == 1
    assert refreshed_hook_counts["transaction_FULL"] == 4
    record = refreshed.endpoint_records[0]
    assert record["endpoint_diagnostic"] == "refresh"
    assert record["published_endpoint_output"] == "oracle_full"
    assert record["rng_before_sha256"] == record["rng_restored_sha256"]
    assert len(record["site_metrics"]) == 570


def test_trajectory_callback_retains_primary_replay_oracle_and_committed_states() -> None:
    events: list[dict[str, object]] = []
    _run("observe", events)

    assert events[0]["phase"] == "initial"
    assert sum(event["phase"] == "primary" for event in events) == 5
    assert sum(event["phase"] == "replay" for event in events) == 3
    assert sum(event["phase"] == "endpoint_oracle" for event in events) == 1
    assert sum(event["phase"] == "committed" for event in events) == 5
    oracle = next(event for event in events if event["phase"] == "endpoint_oracle")
    assert oracle["window_left"] == 1
    assert oracle["window_right"] == 4
    assert oracle["published"] is False


@pytest.mark.parametrize("mode", ["observe", "refresh"])
def test_site_state_rows_are_absent_without_explicit_opt_in(mode: str) -> None:
    loop, _hooks, _rng = _build_loop(mode, site_diagnostics=False)
    result = loop.run(np.array([1.0]))

    record = result.endpoint_records[0]
    assert "site_metrics_schema" not in record
    assert "site_metrics_comparisons" not in record
    assert "site_metrics_orders" not in record
    assert "site_metrics" not in record


@pytest.mark.parametrize("mode", ["observe", "refresh"])
def test_site_diagnostic_opt_in_does_not_change_endpoint_semantics(mode: str) -> None:
    plain_loop, plain_hooks, plain_rng = _build_loop(mode, site_diagnostics=False)
    traced_loop, traced_hooks, traced_rng = _build_loop(mode, site_diagnostics=True)

    plain = plain_loop.run(np.array([1.0]))
    traced = traced_loop.run(np.array([1.0]))

    assert np.array_equal(plain.latent, traced.latent)
    assert plain.primary_counts == traced.primary_counts
    assert plain.hook_counts == traced.hook_counts
    assert plain.reflected_windows == traced.reflected_windows
    assert plain.scheduler_calls == traced.scheduler_calls
    assert plain_rng == traced_rng
    assert all(
        plain_hooks.histories[site].anchor_step
        == traced_hooks.histories[site].anchor_step
        and set(plain_hooks.histories[site].factors)
        == set(traced_hooks.histories[site].factors)
        and all(
            np.array_equal(
                plain_hooks.histories[site].factors[order],
                traced_hooks.histories[site].factors[order],
            )
            for order in plain_hooks.histories[site].factors
        )
        for site in FEATURE_SITES
    )
    site_keys = {
        "site_metrics_schema",
        "site_metrics_comparisons",
        "site_metrics_orders",
        "site_metrics",
    }
    plain_record = dict(plain.endpoint_records[0])
    traced_record = dict(traced.endpoint_records[0])
    for key in site_keys:
        traced_record.pop(key)
    assert plain_record == traced_record


def test_endpoint_mode_rejects_noncanonical_scope() -> None:
    for n in (6, 8):
        for mode in ("observe", "refresh"):
            config = MethodConfig(
                method="taylorseer",
                n=n,
                z_enabled=True,
                max_order=1,
                fusion_weight="linear",
                reflection_backend="taylorseer_block",
                endpoint_diagnostic=mode,
                endpoint_site_diagnostics=True,
            )
            assert config.n == n
            assert config.endpoint_diagnostic == mode

    for n in (1, 7, 9):
        with pytest.raises(ValueError, match=r"N in \{6, 8\}"):
            MethodConfig(
                method="taylorseer",
                n=n,
                z_enabled=True,
                max_order=1,
                fusion_weight="linear",
                reflection_backend="taylorseer_block",
                endpoint_diagnostic="observe",
            )

    with pytest.raises(ValueError, match="require observe or refresh"):
        MethodConfig(
            method="taylorseer",
            n=6,
            z_enabled=True,
            max_order=1,
            fusion_weight="linear",
            reflection_backend="taylorseer_block",
            endpoint_diagnostic="off",
            endpoint_site_diagnostics=True,
        )
    with pytest.raises(ValueError, match="must be a boolean"):
        MethodConfig(
            method="taylorseer",
            n=6,
            z_enabled=True,
            max_order=1,
            fusion_weight="linear",
            reflection_backend="taylorseer_block",
            endpoint_diagnostic="observe",
            endpoint_site_diagnostics=1,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="canonical TaylorSeer"):
        MethodConfig(
            method="taylorseer",
            n=6,
            z_enabled=True,
            max_order=1,
            fusion_weight="linear",
            reflection_backend="root_residual_linear",
            endpoint_diagnostic="observe",
        )
    with pytest.raises(ValueError, match="canonical TaylorSeer"):
        MethodConfig(
            method="taylorseer",
            n=6,
            z_enabled=True,
            max_order=1,
            fusion_weight="linear",
            reflection_backend="root_residual_linear",
            endpoint_diagnostic="refresh",
        )


@pytest.mark.parametrize("mode", ["observe", "refresh"])
def test_endpoint_failure_restores_histories_rng_counters_and_scheduler(mode: str) -> None:
    loop, hooks, rng = _build_loop(mode, fail_diagnostic=True)

    with pytest.raises(RuntimeError, match="diagnostic boom"):
        loop.run(np.array([1.0]))

    assert hooks.session is None
    assert rng["value"] == 8
    assert loop.scheduler_calls == 8
    assert all(history.anchor_step == 4 for history in hooks.histories.values())
    assert all(0 in history.factors for history in hooks.histories.values())
    assert hooks.execution_counts["failed_transaction"] == 0
