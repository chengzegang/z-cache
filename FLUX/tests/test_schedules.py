import json
from pathlib import Path

from zcache_flux.schedules import (
    assert_pair_schedule,
    build_schedule,
    convert_legacy_frozen_schedule,
    load_frozen_schedule,
)
from zcache_flux.types import Action


def _full_steps(n: int) -> list[int]:
    trace = build_schedule("taylorseer", steps=50, n=n)
    return [item.step for item in trace.decisions if item.action is Action.FULL]


def test_n678_fixed_anchor_schedules() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "golden_flux_contract.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    for n in (6, 7, 8):
        assert _full_steps(n) == fixture["full_steps"][str(n)]


def test_fixed_schedule_leaves_terminal_partial_interval_on_predictor() -> None:
    trace = build_schedule("taylorseer", steps=50, n=6)
    assert trace.decisions[-1].action is Action.PREDICT


def test_force_final_full_preserves_a_natural_anchor() -> None:
    # A natural terminal anchor keeps its original reason and identity in either mode.
    natural = build_schedule("taylorseer", steps=9, n=6)
    assert natural.decisions[-1].action is Action.FULL
    assert build_schedule("taylorseer", steps=9, n=6, force_final_full=True) == natural


def test_force_final_full_on_reuse_and_threshold_schedules() -> None:
    for method in ("magcache", "teacache"):
        fixed = build_schedule(method, steps=10, n=6)
        forced = build_schedule(method, steps=10, n=6, force_final_full=True)
        assert fixed.decisions[-1].action is Action.REUSE
        assert forced.decisions[-1].action is Action.FULL
        assert fixed.decisions[:-1] == forced.decisions[:-1]
        # The threshold controller already schedules its terminal step as FULL.
        options = {"signals": [0.1] * 10, "parameters": {"threshold": 0.7, "max_skip": 5}}
        threshold = build_schedule(method, steps=10, n=6, **options)
        assert threshold.decisions[-1].action is Action.FULL
        assert build_schedule(method, steps=10, n=6, force_final_full=True, **options) == threshold


def test_primary_action_ownership() -> None:
    signals = [0.0] * 50
    sen = build_schedule(
        "sencache",
        steps=50,
        n=6,
        signals=signals,
        parameters={"threshold": 1.0, "max_skip": 5},
    )
    d2 = build_schedule(
        "d2cache",
        steps=50,
        n=6,
        signals=signals,
        parameters={"threshold": 1.0, "max_skip": 5},
    )
    assert {item.action for item in sen.decisions} == {Action.FULL, Action.REUSE}
    assert {item.action for item in d2.decisions} == {Action.FULL, Action.PREDICT}


def test_dynamic_trace_is_frozen_for_base_z_pair() -> None:
    signals = [0.2] * 50
    base = build_schedule(
        "teacache",
        steps=50,
        n=6,
        signals=signals,
        parameters={"threshold": 0.7, "max_skip": 5},
    )
    replay = build_schedule(
        "teacache",
        steps=50,
        n=6,
        signals=signals,
        parameters={"threshold": 0.7, "max_skip": 5},
    )
    assert_pair_schedule(base, replay)
    assert base.digest == replay.digest


def test_reviewed_frozen_schedule_round_trip(tmp_path) -> None:
    trace = build_schedule("speca_o2", steps=50, n=6)
    path = tmp_path / "schedule.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "method": "speca_o2",
                "digest": trace.digest,
                "decisions": [item.as_dict() for item in trace.decisions],
            }
        )
    )
    assert (
        load_frozen_schedule(path, expected_method="speca_o2", expected_steps=50).digest
        == trace.digest
    )


def test_legacy_schedule_conversion_binds_identity(tmp_path: Path) -> None:
    source = tmp_path / "old.jsonl"
    output = tmp_path / "new.json"
    source.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "base_cache_id": "magcache",
                "equivalent_n": 6,
                "prompt_index": 0,
                "prompt_sha256": "a" * 64,
                "seed": 0,
                "model_revision": "b" * 40,
                "num_inference_steps": 2,
                "schedule_sha256": "c" * 64,
                "base_config_sha256": "d" * 64,
                "decisions": [
                    {"step_index": 0, "mode": "FULL", "reason": "first"},
                    {"step_index": 1, "mode": "REUSE", "reason": "cached"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    converted = convert_legacy_frozen_schedule(
        source,
        output,
        method="magcache",
        n=6,
        prompt_index=0,
        prompt_sha256="a" * 64,
        seed=0,
        model_revision="b" * 40,
        steps=2,
    )
    assert converted["provenance"]["legacy_schedule_sha256"] == "c" * 64
    assert (
        load_frozen_schedule(output, expected_method="magcache", expected_steps=2).digest
        == converted["digest"]
    )
