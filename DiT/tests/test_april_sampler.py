"""Regression cases from the April 23 sampler's forward and fusion trace."""

from collections import Counter
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from zcache_dit.receipts import ExecutionTracker
from zcache_dit.vendor.april_schedule import april_schedule, april_zcache_sample_loop


@pytest.mark.parametrize(("n", "full", "merges"), [
    (5, [49, 45, 40, 35, 30, 25, 20, 15, 10, 5], [45, 40, 35, 30, 25, 20, 15, 10]),
    (6, [49, 44, 38, 32, 26, 20, 14, 8, 2], [44, 38, 32, 26, 20, 14, 8]),
    (7, [49, 43, 36, 29, 22, 15, 8, 1], [43, 36, 29, 22, 15]),
])
def test_april_anchors_and_endpoint_only_replay(n, full, merges):
    events = list(april_schedule(50, n))
    assert [step for step, action in events if action in {"probe", "full"}] == full
    assert [step for step, action in events if action == "probe"] == merges
    assert [step for step, action in events if action == "merge"] == merges
    assert [step for step, action in events if action != "probe"] == list(range(49, 0, -1))
    assert list(april_schedule(50, n, force_final_full=True)) == [*events, (0, "full")]


def test_actual_loop_discards_probe_and_commits_the_five_merges(monkeypatch):
    # Replace Torch's timestep allocation only. Distinct scalar updates make
    # a carried probe return or a dropped DDIM merge visible in the output.
    torch = SimpleNamespace(full=lambda shape, step, **kwargs: [step] * shape[0],
                            long=int, no_grad=nullcontext)
    monkeypatch.setitem(sys.modules, "torch", torch)
    tracker = ExecutionTracker()
    past_anchors = []

    def call(kind, latent, t, cache):
        tracker.record(kind, t[0], cache)
        if cache["merge_features"]:
            assert cache["last_activated_step"] == t[0]
            assert cache["max_order"] == 4
            assert cache["weight"] == 1 - 0.33
            past_anchors.append(cache["second_last_activated_step"])
        return {"sample": latent + (1000 if kind == "probe" else 1)}

    diffusion = SimpleNamespace(
        num_timesteps=50,
        p_sample=lambda model, x, t, **kw: call("probe", x, t, kw["cache_dict"]),
        ddim_sample=lambda model, x, t, **kw: call("ddim", x, t, kw["cache_dict"]),
    )
    result = april_zcache_sample_loop(diffusion, None, (1,), forecast_steps=7, noise=0, device="cpu")
    assert result == 49
    assert past_anchors == [49, 43, 36, 29, 22]
    assert tracker.summary() == {
        "total_model_calls": 54, "full_calls": 8, "predict_calls": 46, "primary_calls": 49,
        "primary_ddim_calls": 44, "future_anchor_probe_calls": 5,
        "replay_calls": 5, "replay_endpoint_updates": 5,
    }


def test_short_grid_uses_the_original_modulo_phase_without_a_probe():
    # For these valid short grids the original enters its tail immediately.
    # The initial last-activated sentinel is -1, so the first FULL can be later.
    assert list(april_schedule(4, 2)) == [(3, "full"), (2, "predict"), (1, "full")]
    assert list(april_schedule(5, 2)) == [(4, "predict"), (3, "full"),
                                          (2, "predict"), (1, "full")]
    assert Counter(action for _, action in april_schedule(1000, 998)) == {"predict": 998, "full": 1}
