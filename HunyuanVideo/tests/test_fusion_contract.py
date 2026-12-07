# SPDX-License-Identifier: MIT
"""Execute real native control flow on CPU fakes; do not claim GPU parity."""

from __future__ import annotations

import ast
import copy
import importlib.util
import math
import random
import time
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from zcache_hunyuanvideo import cli
from zcache_hunyuanvideo.fusion_weights import FUSION_FUNCTIONS, fusion_weight, make_fusion_weight_fn


NATIVE = Path(importlib.util.find_spec("hyvideo").origin).parent
PIPELINE = NATIVE / "diffusion/pipelines/pipeline_hunyuan_video.py"


def source_function(path, name):
    """Extract the installed implementation without importing CUDA dependencies."""
    matches = [node for node in ast.walk(ast.parse(path.read_text()))
               if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(matches) == 1
    node = matches[0]
    node.decorator_list = []
    return node


def execute_nodes(nodes, namespace, path):
    # Deferred annotations keep the original typed signatures intact on fakes.
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("order, expected", [
    (1, [Fraction(1, 4), Fraction(1, 10), Fraction(1, 82), Fraction(5, 32)]),
    (2, [Fraction(1, 4), Fraction(1, 28), Fraction(1, 730), Fraction(53, 512)]),
])
def test_exact_reference_weights_for_both_taylor_orders(order, expected):
    for name, weight in zip(FUSION_FUNCTIONS, expected):
        assert fusion_weight(name, 1, 4, order) == pytest.approx(float(weight))


@pytest.mark.parametrize("name", FUSION_FUNCTIONS)
@pytest.mark.parametrize("order", [1, 2])
def test_endpoints_midpoint_and_reverse_index_orientation(name, order):
    past, future = 47, 41
    weights = [fusion_weight(name, abs(step - past), abs(future - past), order)
               for step in range(past, future - 1, -1)]
    assert weights[0] == 0 and weights[-1] == 1 and weights[3] == 0.5
    assert weights == sorted(weights)
    assert [left + right for left, right in zip(weights, reversed(weights))] == pytest.approx([1] * 7)


@pytest.mark.parametrize("name", [None, "log", "legacy-log", "", "not-a-policy"])
def test_removed_or_unknown_policy_never_falls_back(name):
    with pytest.raises(ValueError, match="Unknown fusion"):
        make_fusion_weight_fn(name, 1)


@pytest.mark.parametrize("current, total, order", [
    (-1, 6, 1), (1, 0, 1), (1, -6, 1), (float("nan"), 6, 1),
    (1, float("inf"), 1), (float("inf"), 6, 1), (1, 6, -1), (1, 6, True),
])
def test_invalid_spans_and_orders_fail(current, total, order):
    with pytest.raises(ValueError):
        fusion_weight("linear", current, total, order)


class RecordingPipeline:
    """Record native loop decisions while replacing only model-facing work."""

    interrupt = False
    scheduler = SimpleNamespace(order=1)

    def __init__(self):
        self.calls = []
        self.cache_objects = []

    def progress_bar(self, **_kwargs):
        return nullcontext(SimpleNamespace(update=lambda: None))

    def _predict_latents(self, latent, *args, cache_dict, **_kwargs):
        if not any(cache is cache_dict for cache in self.cache_objects):
            self.cache_objects.append(cache_dict)
        self.calls.append({key: cache_dict[key] for key in (
            "step", "type", "last_activated_step", "second_last_activated_step",
            "merge_features", "update_merged_features", "weight", "fusion_weight", "max_order")})
        return latent + 1


def run_native_loop(mode, order=1, *, pipeline=None, steps=50, warmup=3, forecast=6):
    """Run the actual denoising loop and actual policy-binding statement."""
    pipeline = pipeline or RecordingPipeline()
    pipeline._num_timesteps = steps
    pipeline.calls = []
    weights = []

    def bind(name, taylor_order):
        function = make_fusion_weight_fn(name, taylor_order)
        def weight(current, total):
            # Recording the call index catches an omitted endpoint helper call
            # even though all policies happen to return 1 at that endpoint.
            weights.append((len(pipeline.calls), name, taylor_order, current, total))
            return function(current, total)
        return weight

    method = source_function(PIPELINE, "__call__")
    factory = next(node for node in method.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "fusion_weight_fn" for target in node.targets))
    loop = next(node for node in method.body if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == "tryout")
    namespace = dict(copy=copy, self=pipeline, torch=SimpleNamespace(flip=lambda value, _axis: list(reversed(value))),
                     tqdm=lambda values, **_kwargs: values, make_fusion_weight_fn=bind,
                     fusion_weight=mode, max_order=order, warmup_steps=1, test_latency=False,
                     test_flops=False, merge_weight=1.0, timesteps=list(range(steps - 1, -1, -1)),
                     num_steps_before_cache=warmup, forecast_steps=forecast, invert_steps=0,
                     latents=0, prompt_embeds=None, prompt_mask=None, prompt_embeds_2=None,
                     freqs_cis=None, embedded_guidance_scale=6, device="cpu", target_dtype=None,
                     autocast_enabled=False, extra_step_kwargs={}, callback_on_step_end=None, callback=None)
    execute_nodes([source_function(PIPELINE, "cache_init"), factory, loop], namespace, PIPELINE)
    return pipeline, weights


@pytest.mark.parametrize("mode", FUSION_FUNCTIONS)
@pytest.mark.parametrize("order", [1, 2])
def test_actual_replay_and_closing_sites_use_selected_policy(mode, order):
    pipeline, weights = run_native_loop(mode, order)
    calls = pipeline.calls
    merged = [(index, call) for index, call in enumerate(calls) if call["merge_features"]]
    assert len(calls) == 86 and len(merged) == 36
    assert sum(call["update_merged_features"] for _, call in merged) == 6
    assert [call["step"] for call in calls if not call["merge_features"]] == list(range(49, -1, -1))
    assert [row[0] for row in weights] == [index for index, _ in merged]
    for (_, call), (_, name, configured_order, current, total) in zip(merged, weights):
        past, future, step = call["second_last_activated_step"], call["last_activated_step"], call["step"]
        assert future <= step <= past
        assert (name, configured_order) == (mode, order)
        assert (current, total) == (past - step, past - future)
        assert call["weight"] == pytest.approx(fusion_weight(mode, current, total, order))
        assert call["fusion_weight"] == mode and call["max_order"] == order
        if call["update_merged_features"]:
            assert step == future and call["weight"] == 1
    assert [call["step"] for _, call in merged[:6]] == [46, 45, 44, 43, 42, 41]
    # Modes must not change anchors, invocation counts or the native tail.
    baseline, _ = run_native_loop("linear", order)
    def schedule(rows):
        return [{key: value for key, value in row.items() if key not in {"weight", "fusion_weight"}} for row in rows]
    assert schedule(calls) == schedule(baseline.calls)


def test_native_loop_policy_and_cache_are_isolated_between_invocations():
    pipeline, _ = run_native_loop("linear")
    first = copy.deepcopy(pipeline.calls)
    run_native_loop("variance-optimal", 2, pipeline=pipeline)
    assert {call["fusion_weight"] for call in pipeline.calls} == {"variance-optimal"}
    run_native_loop("linear", pipeline=pipeline)
    assert pipeline.calls == first
    assert len(pipeline.cache_objects) == 3


@pytest.mark.parametrize("mode", ["log", "legacy-log", None])
def test_direct_native_pipeline_rejects_mode_before_state_mutation(mode):
    namespace = {"make_fusion_weight_fn": make_fusion_weight_fn}
    execute_nodes([source_function(PIPELINE, "__call__")], namespace, PIPELINE)
    untouched = SimpleNamespace(marker="untouched")
    with pytest.raises(ValueError, match="Unknown fusion"):
        namespace["__call__"](untouched, "test", 480, 640, 65, fusion_weight=mode)
    assert vars(untouched) == {"marker": "untouched"}


def native_predict():
    class Tensor:
        pass
    namespace = dict(torch=SimpleNamespace(Tensor=Tensor, Generator=lambda _device: SimpleNamespace(manual_seed=lambda seed: seed)),
                     time=time, random=random, logger=SimpleNamespace(info=lambda *_: None, debug=lambda *_: None),
                     align_to=lambda size, multiple: math.ceil(size / multiple) * multiple,
                     FlowMatchDiscreteScheduler=lambda **kwargs: SimpleNamespace(**kwargs),
                     make_fusion_weight_fn=make_fusion_weight_fn)
    path = NATIVE / "inference.py"
    execute_nodes([source_function(path, "predict")], namespace, path)
    return namespace["predict"]


@pytest.mark.parametrize("mode", FUSION_FUNCTIONS)
def test_real_native_predict_forwards_mode_and_order_to_pipeline(mode):
    received = []
    class Pipeline:
        def __call__(self, **kwargs):
            received.append(kwargs)
            return ["decoded sentinel"]
    sampler = SimpleNamespace(device="cpu", default_negative_prompt="", pipeline=Pipeline(),
                              get_rotary_pos_embed=lambda *_: (SimpleNamespace(shape=(1,)), None),
                              args=SimpleNamespace(flow_reverse=True, flow_solver="euler", vae="884-16c-hy", vae_tiling=True))
    result = native_predict()(sampler, "test", seed=0, fusion_weight=mode, max_order=2)
    assert received[0]["fusion_weight"] == mode and received[0]["max_order"] == 2
    assert result["fusion_weight"] == mode and result["samples"] == "decoded sentinel"


def test_real_native_predict_rejects_log_before_scheduler_change():
    sampler = SimpleNamespace(marker="untouched")
    with pytest.raises(ValueError, match="Unknown fusion"):
        native_predict()(sampler, "test", fusion_weight="log")
    assert vars(sampler) == {"marker": "untouched"}


@pytest.mark.parametrize("mode", FUSION_FUNCTIONS)
def test_cli_execute_passes_selection_and_returns_observed_mode(monkeypatch, tmp_path, mode):
    args = cli.parse_args(["sample", "--model-root", str(tmp_path), "--prompt", "test", "--dry-run",
                           "--fusion-weight", mode, "--max-order", "2"])
    assert cli.build_plan(args)["cache"]["fusion_weight"] == mode
    seen = []
    samples = SimpleNamespace(shape=(1, 3, args.frames, args.height, args.width))
    sampler = SimpleNamespace(pipeline=object(), predict=lambda **kwargs: (
        seen.append(kwargs) or {"samples": samples, "seeds": [args.seed], "fusion_weight": kwargs["fusion_weight"]}))
    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None, get_device_name=lambda: "CPU fake"),
                            version=SimpleNamespace(cuda=None), inference_mode=nullcontext,
                            isfinite=lambda _: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)))
    monkeypatch.setattr(cli, "_load_backend", lambda _: (torch, sampler, lambda *args, **kwargs: None))
    monkeypatch.setattr(cli.metadata, "version", lambda _: "test")
    recorder = SimpleNamespace(attach=lambda _: nullcontext(), validate_completed=lambda: None,
                               counts={"transformer_taylor_completed": 1}, events=[{"merge_features": True}])
    result = cli.execute(args, recorder, tmp_path / "fixture.mp4")
    assert seen[0]["fusion_weight"] == mode and seen[0]["max_order"] == 2
    assert result["fusion_weight"] == mode


@pytest.mark.parametrize("order", [1, 2])
def test_actual_taylor_merge_preserves_future_orientation_and_single_gate(order):
    path = NATIVE / "modules/taylor_utils.py"
    namespace = {"math": math, "torch": SimpleNamespace(zeros_like=lambda _: 0)}
    execute_nodes([source_function(path, "taylor_formula"), source_function(path, "_merge_values")], namespace, path)
    past = {0: 10, 1: 2, 2: 3}
    future = {0: 100, 1: -3, 2: 2}
    past = {key: value for key, value in past.items() if key <= order}
    future = {key: value for key, value in future.items() if key <= order}
    past_prediction = 6 if order == 1 else 12
    future_prediction = 88 if order == 1 else 104
    weight = fusion_weight("remainder-ratio", 2, 6, order)
    result, merged = namespace["_merge_values"](7, -0.3, past, future, 45, 41, 47, weight)
    expected = (1 - weight) * past_prediction + weight * future_prediction
    assert merged == pytest.approx(expected)
    assert result == pytest.approx(7 - 0.3 * expected)
