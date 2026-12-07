from __future__ import annotations

import gc
import hashlib
import json
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from zcache_flux.endpoint import (
    SITE_METRIC_ORDERS,
    SITE_METRICS_COMPARISONS,
)
from zcache_flux.hooks import (
    EXPECTED_FEATURE_SITES,
    EXPECTED_INACTIVE_SITES,
    FluxRootResidualHookBank,
    FluxTaylorHookBank,
    HookContractError,
)
from zcache_flux.taylor import TaylorHistory
from zcache_flux.types import Action, MethodConfig
from zcache_flux import cli, diffusers_runtime, hooks, taylor
from zcache_flux.runtime import FluxExperimentLoop, PrimaryResidualPath
from zcache_flux.schedules import build_schedule


class FakeModule:
    def __init__(self, value: float) -> None:
        self.value = value
        self.forward = self._original

    def _original(self, value: np.ndarray) -> np.ndarray:
        return value + self.value

    def __call__(self, value: np.ndarray) -> np.ndarray:
        return self.forward(value)


class FakeRegistry:
    registries: dict[int, FakeRegistry] = {}

    def __init__(self, module: FakeModule) -> None:
        self.module = module
        self.hooks: dict[str, object] = {}

    @classmethod
    def check_if_exists_or_initialize(cls, module: FakeModule) -> FakeRegistry:
        return cls.registries.setdefault(id(module), cls(module))

    def register_hook(self, hook: object, name: str) -> None:
        hook.fn_ref = SimpleNamespace(original_forward=self.module.forward)
        self.hooks[name] = hook
        self.module.forward = lambda *args, **kwargs: hook.new_forward(self.module, *args, **kwargs)

    def get_hook(self, name: str) -> object | None:
        return self.hooks.get(name)

    def remove_hook(self, name: str, recurse: bool = False) -> None:
        del recurse
        hook = self.hooks.pop(name, None)
        if hook is not None:
            self.module.forward = hook.fn_ref.original_forward


class FakeModelHook:
    pass


class FunctionalModule:
    def __init__(self, function) -> None:
        self.function = function
        self.calls = 0
        self.forward = self._original

    def _original(self, *args, **kwargs):
        self.calls += 1
        return self.function(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class FakeOuterFluxTransformer:
    """Small structural double for the installed FLUX outer forward path."""

    def __init__(self) -> None:
        self.x_embedder = FunctionalModule(lambda hidden_states: hidden_states + 10.0)
        self.time_text_embed = FunctionalModule(lambda timestep: timestep)

        def block(
            *,
            hidden_states: np.ndarray,
            encoder_hidden_states: np.ndarray,
            **_kwargs,
        ):
            return encoder_hidden_states + 1.0, hidden_states + 2.0

        double_block = FunctionalModule(block)
        double_block.norm1 = FunctionalModule(lambda hidden_states, emb: (hidden_states + emb,))
        self.transformer_blocks = [double_block]
        self.single_transformer_blocks = [FunctionalModule(block)]
        self.norm_out = FunctionalModule(lambda hidden_states, temb: hidden_states + temb)

    def __call__(self, hidden_states: np.ndarray, timestep: np.ndarray) -> np.ndarray:
        hidden_states = self.x_embedder(hidden_states)
        temb = self.time_text_embed(timestep)
        encoder_hidden_states = np.zeros_like(hidden_states)
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
            )
        for block in self.single_transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
            )
        return self.norm_out(hidden_states, temb)


class FakeFluxTransformer:
    def __init__(self) -> None:
        self.modules: dict[str, FakeModule] = {}
        for block in range(19):
            for suffix in ("attn", "ff", "ff_context"):
                self.modules[f"transformer_blocks.{block}.{suffix}"] = FakeModule(1.0)
        for block in range(38):
            prefix = f"single_transformer_blocks.{block}"
            for suffix in ("attn", "proj_mlp", "proj_out"):
                self.modules[f"{prefix}.{suffix}"] = FakeModule(1.0)

    def named_modules(self):
        return self.modules.items()

    def get_submodule(self, name: str) -> FakeModule:
        return self.modules[name]

    def run_sites(self, value: np.ndarray) -> dict[str, np.ndarray]:
        outputs = {}
        for name, module in self.modules.items():
            if name.startswith("transformer_blocks.") or name.endswith(("attn", "proj_mlp")):
                outputs[name] = module(value)
            if name.endswith("proj_out"):
                outputs[name] = module(value)
        return outputs


@pytest.fixture(autouse=True)
def _clear_registries() -> None:
    FakeRegistry.registries.clear()


def test_real_flux_shape_has_95_features_and_76_inactive_sites() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    assert len(bank.feature_sites) == EXPECTED_FEATURE_SITES
    assert len(bank.inactive_sites) == EXPECTED_INACTIVE_SITES
    bank.remove()


@pytest.mark.parametrize("bank_kind", ["taylor", "root"])
def test_retired_hooks_release_cached_values_before_cyclic_gc(bank_kind):
    # Keep an uninstalled hook alive like a pending Diffusers forward-reference
    # cycle. The next generation must not wait for the cyclic collector.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        options = {"hook_registry_cls": FakeRegistry, "model_hook_cls": FakeModelHook}
        marker = np.ones(1)
        marker_ref = weakref.ref(marker)
        if bank_kind == "taylor":
            bank = FluxTaylorHookBank(FakeFluxTransformer(), **options)
            bank.histories[bank.feature_sites[0]].factors[0] = marker
        else:
            bank = FluxRootResidualHookBank(FakeOuterFluxTransformer(), **options)
            bank.previous_modulated_input = marker
            bank.sencache_reference_modulated_input = marker
        bank_ref = weakref.ref(bank)
        registry = next(iter(FakeRegistry.registries.values()))
        retired_hook = next(iter(registry.hooks.values()))
        del marker

        bank.execution_counts["completed"] = 3
        bank.remove()
        bank.remove()  # A caller may also clean up in its outer exception handler.
        assert marker_ref() is None
        assert bank.execution_counts["completed"] == 3
        assert all(not registry.hooks for registry in FakeRegistry.registries.values())
        del bank
        assert bank_ref() is None
        assert retired_hook is not None
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("bank_type, model_type", [
    (FluxTaylorHookBank, FakeFluxTransformer),
    (FluxRootResidualHookBank, FakeOuterFluxTransformer),
])
def test_interrupted_hook_installation_rolls_back_registered_hooks(monkeypatch, bank_type, model_type):
    register = FakeRegistry.register_hook
    calls = 0

    def interrupt_third_install(registry, hook, name):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        register(registry, hook, name)

    monkeypatch.setattr(FakeRegistry, "register_hook", interrupt_third_install)
    with pytest.raises(KeyboardInterrupt):
        bank_type(model_type(), hook_registry_cls=FakeRegistry, model_hook_cls=FakeModelHook)
    assert calls == 3
    assert all(not registry.hooks for registry in FakeRegistry.registries.values())


@pytest.mark.parametrize("failure", ["root_install", "loop_init", "loop_run", None])
def test_run_prepared_unwinds_each_installed_bank_in_reverse_order(monkeypatch, failure):
    removed = []
    pipeline = SimpleNamespace(transformer=object())
    prepared = SimpleNamespace(timesteps=(0, 1, 2, 3), latent=object())
    method = MethodConfig("taylorseer", n=6, z_enabled=True, reflection_backend="root_residual_linear")

    def install_root(*args, **kwargs):
        if failure == "root_install":
            raise RuntimeError(failure)
        return SimpleNamespace(remove=lambda: removed.append("root"))

    class Loop:
        def __init__(self, **kwargs):
            if failure == "loop_init":
                raise RuntimeError(failure)

        def run(self, latent):
            if failure == "loop_run":
                raise RuntimeError(failure)
            return SimpleNamespace(latent=latent)

    monkeypatch.setattr(diffusers_runtime, "FluxTaylorHookBank",
                        lambda *args, **kwargs: SimpleNamespace(remove=lambda: removed.append("taylor")))
    monkeypatch.setattr(diffusers_runtime, "FluxRootResidualHookBank", install_root)
    monkeypatch.setattr(diffusers_runtime, "FluxExperimentLoop", Loop)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            diffusers_runtime.run_prepared(pipeline, prepared, method)
    else:
        latent, _ = diffusers_runtime.run_prepared(pipeline, prepared, method)
        assert latent is prepared.latent
    assert removed == (["taylor"] if failure == "root_install" else ["root", "taylor"])


def test_predict_bypasses_every_feature_and_inactive_site() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    with bank.transaction(Action.FULL, 0):
        transformer.run_sites(np.array([1.0]))
    with bank.transaction(Action.PREDICT, 1):
        transformer.run_sites(np.array([999.0]))
    assert bank.execution_counts["feature_bypass"] == EXPECTED_FEATURE_SITES
    assert bank.execution_counts["inactive_bypass"] == EXPECTED_INACTIVE_SITES
    bank.remove()


def test_removing_hooks_restores_bit_exact_native_full() -> None:
    transformer = FakeFluxTransformer()
    module = transformer.get_submodule("transformer_blocks.0.attn")
    value = np.array([3.0], dtype=np.float32)
    native = module(value)
    bank = FluxTaylorHookBank(
        transformer,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    bank.remove()
    hook_disabled = module(value)
    assert np.max(np.abs(native - hook_disabled)) == 0.0


FUSION_CASES = [
    ("linear", 1 / 6),
    ("remainder-ratio", 1 / 26),
    ("variance-optimal", 1 / 626),
    ("jet-smoothstep", 2 / 27),
]


def constant_histories(sites, step, value):
    """Build independently controlled anchors so an incorrect weight is visible."""
    return {site: TaylorHistory(max_order=1, anchor_step=step, factors={0: np.array([value])}) for site in sites}


@pytest.mark.parametrize("mode, expected_weight", FUSION_CASES)
def test_real_site_hooks_apply_each_policy_at_an_interior_point(mode, expected_weight):
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(transformer, max_order=1,
                             hook_registry_cls=FakeRegistry, model_hook_cls=FakeModelHook)
    past = constant_histories(bank.feature_sites, 0, 2.0)
    bank.histories = constant_histories(bank.feature_sites, 6, 10.0)
    try:
        with bank.transaction(Action.PREDICT, 1, reflection_past=past,
                              fusion_weight=mode, reflection_left=0, reflection_right=6):
            outputs = transformer.run_sites(np.array([999.0]))
        for site in bank.feature_sites:
            assert outputs[site] == pytest.approx([2 + 8 * expected_weight])
    finally:
        bank.remove()


@pytest.mark.parametrize("mode, expected_weight", FUSION_CASES)
def test_native_block_merge_receives_selected_interior_and_closing_weight(monkeypatch, mode, expected_weight):
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(transformer, max_order=1,
                             hook_registry_cls=FakeRegistry, model_hook_cls=FakeModelHook)
    site = bank.feature_sites[0]
    past = constant_histories(bank.feature_sites, 0, 2.0)
    bank.histories = constant_histories(bank.feature_sites, 6, 10.0)
    seen = []
    def compiled_boundary(hidden, gate, past_history, future_history, *, step, weight, leaf_index):
        seen.append((step, weight, gate))
        # Replace only the compiled kernel, preserving the real policy call
        # and its location relative to the residual gate.
        merged = (1 - weight) * past_history.predict(step) + weight * future_history.predict(step)
        return hidden + gate * merged, merged
    monkeypatch.setattr(hooks, "_compiled_merge_values", compiled_boundary)
    try:
        for step, expected in ((1, expected_weight), (6, 1.0)):
            session = hooks.HookSession(action=Action.PREDICT, step=step, injected={},
                                        reflection_past=past, fusion_weight=mode,
                                        reflection_left=0, reflection_right=6)
            result, merged = bank._apply_cached_site(site=site, hidden_states=np.array([7.0]),
                                                     gate=-0.3, session=session)
            assert merged == pytest.approx([2 + 8 * expected])
            assert result == pytest.approx([7 - 0.3 * (2 + 8 * expected)])
        assert seen == [(1, expected_weight, -0.3), (6, 1.0, -0.3)]
    finally:
        bank.remove()


@pytest.mark.parametrize("mode", ["log", "legacy-log", "original-linear", None])
def test_invalid_policy_is_rejected_before_any_runtime_state_changes(mode):
    with pytest.raises(ValueError, match="unsupported fusion weight"):
        MethodConfig("full", n=1, fusion_weight=mode)
    with pytest.raises(ValueError, match="unsupported fusion weight"):
        FluxExperimentLoop(schedule=build_schedule("full", steps=4, n=1),
                           transformer_call=lambda *_: pytest.fail("transformer ran"),
                           scheduler_step=lambda *_: pytest.fail("scheduler ran"),
                           primary=PrimaryResidualPath(method="full"), hook_bank=None,
                           root_hook_bank=None, z_enabled=False, fusion_weight=mode)
    # A direct adapter call must reject the policy before even looking for
    # a transformer on this sentinel pipeline, let alone installing hooks.
    with pytest.raises(ValueError, match="unsupported fusion weight"):
        diffusers_runtime.run_prepared(object(), object(), SimpleNamespace(fusion_weight=mode))
    bank = FluxTaylorHookBank(FakeFluxTransformer(), max_order=1,
                             hook_registry_cls=FakeRegistry, model_hook_cls=FakeModelHook)
    try:
        with pytest.raises(ValueError, match="unsupported fusion weight"):
            with bank.transaction(Action.FULL, 0, fusion_weight=mode):
                pytest.fail("invalid hook transaction opened")
        assert bank.session is None and not bank.execution_counts
        assert all(not history.factors for history in bank.histories.values())
    finally:
        bank.remove()


class ArrayTensor(np.ndarray):
    """Only tensor plumbing is faked; the adapter, loop and site hooks stay real."""

    def __new__(cls, values):
        return np.asarray(values, dtype=np.float64).view(cls)

    @property
    def device(self):
        return "cpu"

    def to(self, *args, **kwargs):
        return self

    def expand(self, size):
        return np.broadcast_to(self, (size,)).copy().view(type(self))

    def clone(self):
        return self.copy()


@pytest.mark.parametrize("name, final_action", [
    ("taylorseer", "PREDICT"), ("magcache", "REUSE"), ("teacache", "REUSE"),
])
def test_forced_mode_rejects_conflicting_frozen_schedule_before_installing_hooks(name, final_action):
    trace = build_schedule(name, steps=10, n=6)
    original_digest = trace.digest
    method = MethodConfig(name, n=6, force_final_full=True)
    with pytest.raises(ValueError, match=f"frozen schedule ends in {final_action}"):
        diffusers_runtime.run_prepared(
            object(), SimpleNamespace(timesteps=range(10)), method, schedule_override=trace
        )
    assert trace.digest == original_digest


@pytest.mark.parametrize("force_final", [False, True])
@pytest.mark.parametrize("command", ["sample", "compare"])
@pytest.mark.parametrize("mode, expected_weight", FUSION_CASES)
def test_cli_to_real_adapter_loop_hooks_and_receipts(
    monkeypatch, tmp_path, command, mode, expected_weight, force_final,
):
    class Transformer(FakeFluxTransformer):
        def __call__(self, *, hidden_states, timestep, **_kwargs):
            # A nonlinear native feature keeps past/future extrapolations
            # different, so changing fusion affects actual replay outputs.
            outputs = self.run_sites(hidden_states + timestep**2)
            return (outputs["transformer_blocks.0.attn"],)

    class Scheduler:
        def set_begin_index(self, step):
            self.step_index = step

        def step(self, prediction, timestep, latent, **_kwargs):
            return (latent - 0.01 * prediction,)

    class Image:
        size = (1024, 1024)

        def save(self, path, *, format):
            assert format == "PNG"
            path.write_bytes(b"CPU test image sentinel")

    pipeline = SimpleNamespace(transformer=Transformer(), scheduler=Scheduler())
    def tensor_hash(value):
        return hashlib.sha256(value.tobytes()).hexdigest()

    def prepare(_pipeline, **kwargs):
        latent = ArrayTensor([0.5])
        return diffusers_runtime.PreparedFlux(latent=latent,
            timesteps=tuple(ArrayTensor([1000 * step]) for step in range(kwargs["num_steps"])),
            model_kwargs={}, initial_latent_sha256=tensor_hash(latent))

    torch = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(synchronize=lambda: None),
                            isfinite=lambda value: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: bool(np.isfinite(value).all()))))
    monkeypatch.setattr(hooks, "require_pinned_diffusers", lambda: (FakeRegistry, FakeModelHook))
    monkeypatch.setattr(diffusers_runtime, "prepare_generation", prepare)
    monkeypatch.setattr(diffusers_runtime, "decode_latent", lambda *_args, **_kwargs: Image())
    monkeypatch.setattr(diffusers_runtime, "tensor_sha256", tensor_hash)
    monkeypatch.setattr(cli, "_runtime_api", lambda: (diffusers_runtime, torch))
    monkeypatch.setattr(cli, "_load_pipeline", lambda *_: (pipeline, {
        "model": {"content_sha256": "synthetic-model"}, "runtime": {"CPU_test_double": True}}))
    observed = []
    original_weight = taylor.future_weight
    def observe_weight(selected, **kwargs):
        value = original_weight(selected, **kwargs)
        observed.append({"mode": selected, "value": value, **kwargs})
        return value
    monkeypatch.setattr(taylor, "future_weight", observe_weight)
    output = tmp_path / "run"
    options = ["--force-final-full"] if force_final else []
    args = cli.parse_args([command, "--prompt", "test", "--n", "6", "--steps", "11",
                           "--output", str(output), "--fusion-weight", mode, *options])
    summary = cli.run(args)
    assert summary["status"] == "complete"
    interior = [entry for entry in observed if (entry["step"], entry["left"], entry["right"]) == (3, 2, 8)]
    closing = [entry for entry in observed if entry["step"] == entry["right"]]
    assert len(interior) == EXPECTED_FEATURE_SITES
    assert len(closing) == EXPECTED_FEATURE_SITES * (2 if force_final else 1)
    assert all(entry["value"] == pytest.approx(expected_weight) for entry in interior)
    assert all(entry["value"] == 1 for entry in closing)
    assert {entry["mode"] for entry in observed} == {mode}
    assert {entry["order"] for entry in observed} == {1}
    manifest = json.loads((output / "manifest.json").read_text())
    samples = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    assert len(samples) == (1 if command == "sample" else 3)
    # Read the actual loop receipt to verify that only a nonempty terminal window replays.
    z_result = samples[-1]
    assert z_result["reflected_windows"] == ([[2, 8], [8, 10]] if force_final else [[2, 8]])
    assert z_result["counts"]["scheduler_calls"] == (19 if force_final else 17)
    configs = [arm["method_config"] for arm in manifest["arms"]]
    configs += [record["method_config"] for record in samples + summary["records"]]
    assert all(config["fusion_weight"] == mode and config["max_order"] == 1 for config in configs)
    assert (output / "SHA256SUMS").is_file()
    assert all(not registry.hooks for registry in FakeRegistry.registries.values())


def test_failed_full_does_not_commit_partial_anchor() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    first_site = bank.feature_sites[0]
    with pytest.raises(RuntimeError, match="boom"), bank.transaction(Action.FULL, 0):
        transformer.get_submodule(first_site)(np.array([1.0]))
        raise RuntimeError("boom")
    assert all(not history.factors for history in bank.histories.values())
    assert bank.execution_counts["failed_transaction"] == 1
    bank.remove()


def test_diagnostic_full_observes_all_sites_without_publishing_anchor() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    with bank.transaction(Action.FULL, 0):
        transformer.run_sites(np.array([1.0]))
    anchors = {
        site: (history.anchor_step, dict(history.factors))
        for site, history in bank.histories.items()
    }

    with bank.transaction(Action.FULL, 1, diagnostic_only=True):
        transformer.run_sites(np.array([2.0]))

    assert all(
        history.anchor_step == anchors[site][0]
        and history.factors == anchors[site][1]
        for site, history in bank.histories.items()
    )
    bank.remove()


def _copy_histories(
    histories: dict[str, TaylorHistory],
) -> dict[str, TaylorHistory]:
    copied: dict[str, TaylorHistory] = {}
    for site, history in histories.items():
        target = TaylorHistory(max_order=history.max_order)
        target.anchor_step = history.anchor_step
        target.factors = {
            order: value.copy() for order, value in history.factors.items()
        }
        copied[site] = target
    return copied


def _diagnostic_history_states(
    transformer: FakeFluxTransformer,
    bank: FluxTaylorHookBank,
) -> dict[str, dict[str, TaylorHistory]]:
    with bank.transaction(Action.FULL, 0):
        transformer.run_sites(np.array([1.0], dtype=np.float32))
    past = _copy_histories(bank.histories)
    with bank.transaction(Action.FULL, 1):
        transformer.run_sites(np.array([2.0], dtype=np.float32))
    provisional = _copy_histories(bank.histories)
    canonical: dict[str, TaylorHistory] = {}
    for site, history in past.items():
        target = TaylorHistory(max_order=1)
        target.commit(
            history.stage(1, np.array([2.5], dtype=np.float32))
        )
        canonical[site] = target
    bank.histories = _copy_histories(canonical)
    return {
        "past_anchor": past,
        "provisional_full": provisional,
        "canonical_reconciled": canonical,
    }


def test_diagnostic_full_emits_complete_order_0_1_state_grid() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        max_order=1,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    states = _diagnostic_history_states(transformer, bank)
    canonical_before = _copy_histories(bank.histories)

    with bank.transaction(
        Action.FULL,
        1,
        diagnostic_only=True,
        diagnostic_histories=states,
    ) as session:
        transformer.run_sites(np.array([3.0], dtype=np.float32))

    assert len(session.site_metrics) == (
        EXPECTED_FEATURE_SITES
        * len(SITE_METRIC_ORDERS)
        * len(SITE_METRICS_COMPARISONS)
    )
    assert {
        (row["comparison"], row["order"]) for row in session.site_metrics
    } == {
        (entry["comparison"], order)
        for entry in SITE_METRICS_COMPARISONS
        for order in SITE_METRIC_ORDERS
    }
    first_site = bank.feature_sites[0]
    rows_by_key = {
        (row["comparison"], row["order"], row["site"]): row
        for row in session.site_metrics
    }
    assert rows_by_key[
        ("provisional_full_vs_replay_conditioned_oracle", 0, first_site)
    ]["relative_l2"] == pytest.approx(1.0 / 3.0)
    assert rows_by_key[
        ("provisional_full_vs_replay_conditioned_oracle", 1, first_site)
    ]["relative_l2"] == pytest.approx(1.0)
    assert all(
        bank.histories[site].anchor_step == canonical_before[site].anchor_step
        and set(bank.histories[site].factors) == set(canonical_before[site].factors)
        and all(
            np.array_equal(
                bank.histories[site].factors[order],
                canonical_before[site].factors[order],
            )
            for order in canonical_before[site].factors
        )
        for site in bank.feature_sites
    )
    assert session.diagnostic_histories is None
    assert session.site_metric_terms == {}
    bank.remove()


def test_nonfinite_site_diagnostic_fails_before_refresh_commit() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        max_order=1,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    states = _diagnostic_history_states(transformer, bank)
    bank.histories = _copy_histories(states["past_anchor"])
    before = _copy_histories(bank.histories)

    with pytest.raises(HookContractError, match="non-finite"), bank.transaction(
        Action.FULL,
        1,
        diagnostic_histories=states,
    ):
        transformer.run_sites(np.array([np.nan], dtype=np.float32))

    assert bank.session is None
    assert all(
        bank.histories[site].anchor_step == before[site].anchor_step
        and set(bank.histories[site].factors) == set(before[site].factors)
        and all(
            np.array_equal(
                bank.histories[site].factors[order],
                before[site].factors[order],
            )
            for order in before[site].factors
        )
        for site in bank.feature_sites
    )
    assert bank.execution_counts["failed_transaction"] == 1
    bank.remove()


def test_site_diagnostic_refresh_commits_only_replay_conditioned_oracle() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        max_order=1,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    states = _diagnostic_history_states(transformer, bank)
    bank.histories = _copy_histories(states["past_anchor"])

    with bank.transaction(
        Action.FULL,
        1,
        diagnostic_histories=states,
    ) as session:
        transformer.run_sites(np.array([3.0], dtype=np.float32))

    assert len(session.site_metrics) == 570
    assert all(history.anchor_step == 1 for history in bank.histories.values())
    assert all(
        np.array_equal(history.factors[0], np.array([4.0], dtype=np.float32))
        and np.array_equal(history.factors[1], np.array([2.0], dtype=np.float32))
        for history in bank.histories.values()
    )
    bank.remove()


def test_site_diagnostic_rejects_incomplete_state_registry_before_execution() -> None:
    transformer = FakeFluxTransformer()
    bank = FluxTaylorHookBank(
        transformer,
        max_order=1,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    states = _diagnostic_history_states(transformer, bank)
    states["canonical_reconciled"].pop(bank.feature_sites[0])

    with pytest.raises(
        HookContractError,
        match="does not cover 95 sites",
    ), bank.transaction(
        Action.FULL,
        1,
        diagnostic_only=True,
        diagnostic_histories=states,
    ):
        raise AssertionError("transaction should fail before entry")

    assert bank.session is None
    bank.remove()


def test_root_residual_bypass_keeps_current_outer_projection() -> None:
    transformer = FakeOuterFluxTransformer()
    bank = FluxRootResidualHookBank(
        transformer,
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    with bank.transaction(
        Action.FULL,
        0,
        bypass_blocks=False,
        capture_residual=True,
    ) as full_session:
        full_output = transformer(np.array([1.0]), np.array([0.5]))
    assert np.array_equal(full_session.staged_residual, np.array([4.0]))
    assert np.array_equal(full_output, np.array([15.5]))
    double_calls = transformer.transformer_blocks[0].calls
    single_calls = transformer.single_transformer_blocks[0].calls

    with bank.transaction(
        Action.REUSE,
        1,
        bypass_blocks=True,
        capture_residual=False,
        injected_residual=full_session.staged_residual,
    ):
        reused_output = transformer(np.array([5.0]), np.array([1.0]))
    assert np.array_equal(reused_output, np.array([20.0]))
    assert transformer.transformer_blocks[0].calls == double_calls
    assert transformer.single_transformer_blocks[0].calls == single_calls
    assert bank.execution_counts["double_block_bypass"] == 1
    assert bank.execution_counts["single_block_bypass"] == 1

    bank.remove()
    native_output = transformer(np.array([5.0]), np.array([1.0]))
    assert np.array_equal(native_output, reused_output)


def test_d2_policy_probe_resolves_injection_from_current_trajectory() -> None:
    transformer = FakeOuterFluxTransformer()
    bank = FluxRootResidualHookBank(
        transformer,
        method="d2cache",
        parameters={"score_polynomial": [1.0, 0.0]},
        hook_registry_cls=FakeRegistry,
        model_hook_cls=FakeModelHook,
    )
    with bank.transaction(
        Action.FULL,
        0,
        bypass_blocks=False,
        capture_residual=True,
        run_policy_probe=True,
    ) as first:
        transformer(np.array([1.0]), np.array([0.0]))
    assert first.mapped_score is None

    observed_scores: list[float] = []

    def injected_from_current(session) -> np.ndarray:
        observed_scores.append(session.mapped_score)
        return first.staged_residual

    with bank.transaction(
        Action.PREDICT,
        1,
        bypass_blocks=True,
        capture_residual=False,
        run_policy_probe=True,
        injected_residual=injected_from_current,
    ) as predicted:
        transformer(np.array([2.0]), np.array([0.0]))
    assert predicted.policy_relative_l1 == pytest.approx(1.0 / 11.0)
    assert observed_scores == pytest.approx([1.0 / 11.0])
    assert transformer.transformer_blocks[0].norm1.calls == 2
    bank.remove()
