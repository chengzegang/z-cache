"""Characterize the preserved sampler by executing its real loop on CPU fakes.

The extracted methods are unchanged sampler code. Only tensor creation and the
model-facing DDIM/ancestral operations are replaced, so these tests exercise
the actual loop and catch missing anchors, extra steps, and replay changes.
They make no numerical-equivalence claim about real DiT inference.
"""

from __future__ import annotations

import ast
import importlib.util
from collections import Counter, defaultdict
from contextlib import nullcontext
from fractions import Fraction
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from zcache_dit.vendor.fusion_weights import FUSION_FUNCTIONS, fusion_weight, make_fusion_weight_fn
from zcache_dit.receipts import ExecutionTracker


# Resolve the imported package so the same contract test also checks an
# installed wheel from a clean directory without a source-tree fallback.
SAMPLER_PATH = (
    Path(importlib.util.find_spec("zcache_dit").origin).parent
    / "vendor/diffusion/gaussian_diffusion.py"
)


def sampler_functions(*, weight_factory=make_fusion_weight_fn):
    """Load dependency-free methods without importing the optional GPU stack."""

    names = {
        "_reflection_weight",
        "_past_only_taylor_schedule",
        "zigzag_taylor_ddim_sample_loop_progressive",
    }
    parsed = ast.parse(SAMPLER_PATH.read_text(encoding="utf-8"))
    nodes = [node for node in ast.walk(parsed) if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == names
    namespace = {
        "th": SimpleNamespace(tensor=lambda values, **kwargs: values, no_grad=nullcontext),
        "defaultdict": defaultdict,
        "math": math,
        "make_fusion_weight_fn": weight_factory,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SAMPLER_PATH), "exec"), namespace)
    return namespace


class RecordingDiffusion:
    """Record the sampler's operations while returning inert scalar latents."""

    num_timesteps = 50

    def __init__(self):
        self.calls = []
        self.tracker = ExecutionTracker()

    def record(self, operation, latent, timestep, kwargs):
        cache = kwargs["cache_dict"]
        self.tracker.record("probe" if operation == "future_anchor" else "ddim", cache["step"], cache)
        # Copy the values now: the production loop reuses a mutable cache dict.
        self.calls.append(
            {
                "operation": operation,
                "step": cache["step"],
                "type": cache["type"],
                "replay": cache.get("merge_features", False),
                "commit_replay": cache.get("update_merged_features", False),
                "weight": cache.get("weight"),
                "past_anchor": cache["second_last_activated_step"],
                "future_anchor": cache["last_activated_step"],
                "max_order": cache["max_order"],
                "has_future_cache": "last_cache" in cache,
            }
        )
        assert timestep == [cache["step"]]
        return {"sample": latent + 1}

    def ddim_sample(self, model, latent, timestep, **kwargs):
        return self.record("ddim", latent, timestep, kwargs)

    def p_sample(self, model, latent, timestep, **kwargs):
        return self.record("future_anchor", latent, timestep, kwargs)


def run_recorded_loop(n, *, pure, mode="linear", order=1, **schedule_options):
    diffusion = RecordingDiffusion()
    loop = sampler_functions()["zigzag_taylor_ddim_sample_loop_progressive"]
    list(
        loop(
            diffusion,
            None,
            (1,),
            noise=0,
            device="cpu",
            model_kwargs={},
            forecast_steps=n,
            max_order=order,
            pure_taylor=pure,
            fusion_fn=None if pure else mode,
            **schedule_options,
        )
    )
    return diffusion.calls


@pytest.mark.parametrize("position, expected", [(0, 0), (1, 1 / 6), (3, 0.5), (6, 1)])
def test_linear_is_future_weight(position, expected):
    assert fusion_weight("linear", position, 6, 1) == pytest.approx(expected)


def test_linear_selection_does_not_silently_use_legacy_log():
    reflection = sampler_functions()["_reflection_weight"]
    cache = {"step": 47, "second_last_activated_step": 48, "last_activated_step": 42}
    assert reflection(cache, make_fusion_weight_fn("linear", 1)) == pytest.approx(1 / 6)
    assert reflection(cache, None) == pytest.approx(math.log(2) / math.log(7))


@pytest.mark.parametrize(
    "n, full_steps",
    [(4, [48, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 5, 1]),
     (6, [48, 43, 37, 31, 25, 19, 13, 7, 1]),
     (8, [48, 41, 33, 25, 17, 9, 1])],
)
def test_past_only_preserves_49_primary_steps_and_full_anchors(n, full_steps):
    calls = run_recorded_loop(n, pure=True)
    assert [call["step"] for call in calls] == list(range(49, 0, -1))
    assert [call["step"] for call in calls if call["type"] == "full"] == [49, *full_steps]
    assert all(not call["replay"] for call in calls)
    assert all(not call["has_future_cache"] for call in calls)
    assert all(call["operation"] == "ddim" for call in calls)


@pytest.mark.parametrize("n, expected_full, expected_replay, expected_future", [(4, 14, 40, 10), (6, 10, 36, 6), (8, 8, 32, 4)])
def test_zcache_actual_primary_and_replay_calls(n, expected_full, expected_replay, expected_future):
    calls = run_recorded_loop(n, pure=False)
    primary = [call for call in calls if not call["replay"]]
    replay = [call for call in calls if call["replay"]]
    # The real Z loop includes step zero, unlike the historical pure-Taylor
    # helper. Preserve this observed difference instead of copying its stale
    # source comment that claimed both branches omitted the terminal step.
    assert [call["step"] for call in primary] == list(range(49, -1, -1))
    assert Counter(call["type"] for call in primary) == {"full": expected_full, "taylor": 50 - expected_full}
    assert len(replay) == expected_replay
    assert sum(call["operation"] == "future_anchor" for call in calls) == expected_future
    assert sum(call["commit_replay"] for call in calls) == expected_future
    assert all(call["type"] == "taylor" for call in replay)
    assert all(0 <= call["weight"] <= 1 for call in replay)


@pytest.mark.parametrize("mode", FUSION_FUNCTIONS)
@pytest.mark.parametrize("order", [1, 2])
def test_all_policies_reach_actual_replay_and_closing_sites_with_n6(mode, order):
    diffusion = RecordingDiffusion()
    weights = []

    def bind(name, configured_order):
        function = make_fusion_weight_fn(name, configured_order)

        def observe(current, total):
            # All policies equal one at the closing endpoint. Matching helper
            # call indices catches an omitted closing-policy call nonetheless.
            weights.append((len(diffusion.calls), name, configured_order, current, total))
            return function(current, total)

        return observe

    loop = sampler_functions(weight_factory=bind)["zigzag_taylor_ddim_sample_loop_progressive"]
    list(loop(diffusion, None, (1,), noise=0, device="cpu", model_kwargs={},
              forecast_steps=6, max_order=order, fusion_fn=mode))
    calls = diffusion.calls
    replay = [(index, call) for index, call in enumerate(calls) if call["replay"]]
    assert len(calls) == 86 and len(replay) == 36
    assert sum(call["commit_replay"] for _, call in replay) == 6
    assert [row[0] for row in weights] == [index for index, _ in replay]
    for (_, call), (_, name, configured_order, current, total) in zip(replay, weights):
        assert (name, configured_order, call["max_order"]) == (mode, order, order)
        assert call["future_anchor"] <= call["step"] <= call["past_anchor"]
        assert (current, total) == (call["past_anchor"] - call["step"],
                                    call["past_anchor"] - call["future_anchor"])
        assert call["weight"] == pytest.approx(fusion_weight(mode, current, total, order))
        if call["commit_replay"]:
            assert call["step"] == call["future_anchor"] and call["weight"] == 1

    # At the first interior position of the second N6 interval, r=1/6.
    # These rational expectations are independent of the production helper.
    expected = {
        1: dict(zip(FUSION_FUNCTIONS, [Fraction(1, 6), Fraction(1, 26), Fraction(1, 626), Fraction(2, 27)])),
        2: dict(zip(FUSION_FUNCTIONS, [Fraction(1, 6), Fraction(1, 126), Fraction(1, 15626), Fraction(23, 648)])),
    }
    interior = next(call for _, call in replay if call["past_anchor"] == 43 and call["step"] == 42)
    assert interior["weight"] == pytest.approx(float(expected[order][mode]))
    baseline = run_recorded_loop(6, pure=False, order=order)
    assert [{key: value for key, value in call.items() if key != "weight"} for call in calls] == [
        {key: value for key, value in call.items() if key != "weight"} for call in baseline]
    assert [call["step"] for call in calls if not call["replay"]] == list(range(49, -1, -1))
    past_only = run_recorded_loop(6, pure=True, order=order)
    assert [call["step"] for call in past_only] == list(range(49, 0, -1))
    assert all(call["max_order"] == order and not call["replay"] for call in past_only)


@pytest.mark.parametrize("kwargs, message", [({"forecast_steps": 1}, "forecast_steps"), ({"invert_steps": 1}, "invert_steps"), ({"num_steps_before_cache": 0}, "num_steps_before_cache")])
def test_past_only_rejects_ambiguous_schedule(kwargs, message):
    arguments = {"num_timesteps": 50, "forecast_steps": 6, "invert_steps": 0, "num_steps_before_cache": 1}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        sampler_functions()["_past_only_taylor_schedule"](**arguments)


def test_pure_taylor_and_reflection_are_mutually_exclusive_before_any_calls():
    diffusion = RecordingDiffusion()
    loop = sampler_functions()["zigzag_taylor_ddim_sample_loop_progressive"]
    with pytest.raises(ValueError, match="mutually exclusive"):
        list(loop(diffusion, None, (1,), noise=0, device="cpu", model_kwargs={}, pure_taylor=True, fusion_fn="linear"))
    assert diffusion.calls == []


@pytest.mark.parametrize(
    "pure, expected",
    [(True, {"total_model_calls": 49, "full_calls": 10, "predict_calls": 39,
             "primary_calls": 49, "primary_ddim_calls": 49, "future_anchor_probe_calls": 0,
             "replay_calls": 0, "replay_endpoint_updates": 0}),
     (False, {"total_model_calls": 86, "full_calls": 10, "predict_calls": 76,
              "primary_calls": 50, "primary_ddim_calls": 44, "future_anchor_probe_calls": 6,
              "replay_calls": 36, "replay_endpoint_updates": 6})],
)
def test_receipt_counts_follow_executed_loop_including_unyielded_probe_and_endpoint(pure, expected):
    diffusion = RecordingDiffusion()
    loop = sampler_functions()["zigzag_taylor_ddim_sample_loop_progressive"]
    list(loop(diffusion, None, (1,), noise=0, device="cpu", model_kwargs={},
              forecast_steps=6, max_order=1, pure_taylor=pure,
              fusion_fn=None if pure else "linear"))
    # Counting yielded samples would miss every future probe and endpoint
    # update, so verify the exported receipt against actual recorded calls.
    assert diffusion.tracker.summary() == expected


@pytest.mark.parametrize("n", [5, 6, 7])
@pytest.mark.parametrize("pure", [False, True])
def test_force_final_full_changes_only_step_zero(n, pure):
    """Execute both policies and assert the entire preterminal trace is untouched."""
    historical = run_recorded_loop(n, pure=pure)
    assert run_recorded_loop(n, pure=pure, force_final_full=False) == historical
    forced = run_recorded_loop(n, pure=pure, force_final_full=True)
    assert [event for event in forced if event["step"] != 0] == [
        event for event in historical if event["step"] != 0
    ]
    assert [event["step"] for event in forced if not event["replay"]] == list(range(49, -1, -1))
    assert [event["type"] for event in forced if event["step"] == 0] == ["full"]
    assert forced[-1]["operation"] == "ddim" and not forced[-1]["replay"]
    if pure:
        assert historical[-1]["step"] == 1
    elif n == 7:
        assert forced == historical  # A naturally due terminal anchor executes exactly once.
    else:
        assert historical[-1]["step"] == 0 and historical[-1]["type"] == "taylor"
