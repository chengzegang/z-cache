"""Direct FLUX scheduling formulas for the migrated experiment set."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_json
from .types import Action, ScheduleTrace, StepDecision


def _fixed_interval(
    steps: int, n: int, nonfull: Action, method: str, *, force_final_full: bool = False
) -> ScheduleTrace:
    """Build the recovered schedule: three warmups, then interval ``N``.

    By default a trailing partial interval keeps the cached primary action.
    Opting into a final FULL closes it for reflection when it has an interior.
    """

    if steps < 4:
        raise ValueError("FLUX experiments require at least four denoising steps")
    full_steps = {0, 1, 2}
    full_steps.update(range(2 + n, steps, n))
    decisions = tuple(
        StepDecision(
            step=step,
            action=Action.FULL if step in full_steps else nonfull,
            reason="warmup_or_anchor" if step in full_steps else f"interval_{n}",
        )
        for step in range(steps)
    )
    if force_final_full and decisions[-1].action is not Action.FULL:
        # Keep natural anchors (including their reasons and digests) intact.
        decisions = (*decisions[:-1], StepDecision(steps - 1, Action.FULL, "forced_final_full"))
    return ScheduleTrace(method=method, decisions=decisions)


def _threshold_schedule(
    *,
    method: str,
    steps: int,
    signals: Sequence[float],
    threshold: float,
    max_skip: int,
    nonfull: Action,
    accumulate: bool,
) -> ScheduleTrace:
    """Freeze an online threshold policy into a deterministic replay trace."""

    if len(signals) != steps:
        raise ValueError(f"{method} requires exactly {steps} calibration signals")
    if max_skip < 1:
        raise ValueError("max_skip must be positive")

    decisions: list[StepDecision] = []
    skipped = 0
    accumulator = 0.0
    for step, raw_signal in enumerate(signals):
        terminal = step == steps - 1
        accumulator = accumulator + float(raw_signal) if accumulate else float(raw_signal)
        must_full = step == 0 or terminal or skipped >= max_skip
        threshold_full = accumulator >= threshold
        if must_full or threshold_full:
            reason = "boundary" if step == 0 or terminal else "threshold_or_max_skip"
            decisions.append(StepDecision(step, Action.FULL, reason))
            skipped = 0
            accumulator = 0.0
        else:
            decisions.append(StepDecision(step, nonfull, "below_threshold"))
            skipped += 1
    return ScheduleTrace(method=method, decisions=tuple(decisions))


def build_schedule(
    method: str,
    *,
    steps: int = 50,
    n: int,
    signals: Sequence[float] | None = None,
    parameters: dict[str, Any] | None = None,
    force_final_full: bool = False,
) -> ScheduleTrace:
    """Build one explicit FLUX schedule without a registry or import strings."""

    params = parameters or {}
    if method == "full":
        decisions = tuple(StepDecision(step, Action.FULL, "native_full") for step in range(steps))
        return ScheduleTrace(method=method, decisions=decisions)
    if method in {"taylorseer", "speca_o2"}:
        return _fixed_interval(steps, n, Action.PREDICT, method, force_final_full=force_final_full)
    if method == "magcache":
        if signals is None:
            return _fixed_interval(steps, n, Action.REUSE, method, force_final_full=force_final_full)
        return _threshold_schedule(
            method=method,
            steps=steps,
            signals=signals,
            threshold=float(params["threshold"]),
            max_skip=int(params.get("max_skip", n - 1)),
            nonfull=Action.REUSE,
            accumulate=False,
        )
    if method == "teacache":
        if signals is None:
            return _fixed_interval(steps, n, Action.REUSE, method, force_final_full=force_final_full)
        return _threshold_schedule(
            method=method,
            steps=steps,
            signals=signals,
            threshold=float(params["threshold"]),
            max_skip=int(params.get("max_skip", n - 1)),
            nonfull=Action.REUSE,
            accumulate=True,
        )
    if method == "sencache":
        if signals is None:
            raise ValueError("SenCache requires a calibration signal trace")
        return _threshold_schedule(
            method=method,
            steps=steps,
            signals=signals,
            threshold=float(params["threshold"]),
            max_skip=int(params.get("max_skip", n - 1)),
            nonfull=Action.REUSE,
            accumulate=False,
        )
    if method == "d2cache":
        if signals is None:
            raise ValueError("D2Cache requires a calibration signal trace")
        return _threshold_schedule(
            method=method,
            steps=steps,
            signals=signals,
            threshold=float(params["threshold"]),
            max_skip=int(params.get("max_skip", n - 1)),
            nonfull=Action.PREDICT,
            accumulate=False,
        )
    raise ValueError(f"unsupported FLUX experiment method: {method}")


def assert_pair_schedule(base: ScheduleTrace, plus_z: ScheduleTrace) -> None:
    """Enforce the core Base/+Z ownership contract."""

    if base.digest != plus_z.digest:
        raise ValueError(
            "Base/+Z schedule mismatch: TaylorSeer reflection must not change primary decisions"
        )


def load_frozen_schedule(
    path: Path,
    *,
    expected_method: str,
    expected_steps: int,
    expected_n: int | None = None,
    expected_prompt_index: int | None = None,
    expected_prompt_sha256: str | None = None,
    expected_seed: int | None = None,
    expected_model_revision: str | None = None,
) -> ScheduleTrace:
    """Load a reviewed Base trace and reject any semantic or digest drift."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("method") != expected_method:
        raise ValueError("frozen schedule schema/method mismatch")
    decisions = tuple(
        StepDecision(
            step=int(item["step"]),
            action=Action(item["action"]),
            reason=str(item["reason"]),
        )
        for item in payload["decisions"]
    )
    trace = ScheduleTrace(method=expected_method, decisions=decisions)
    if len(trace.decisions) != expected_steps:
        raise ValueError("frozen schedule length mismatch")
    if payload.get("digest") != trace.digest:
        raise ValueError("frozen schedule digest mismatch")
    provenance = payload.get("provenance")
    expected_identity = {
        "equivalent_n": expected_n,
        "prompt_index": expected_prompt_index,
        "prompt_sha256": expected_prompt_sha256,
        "seed": expected_seed,
        "model_revision": expected_model_revision,
    }
    required_identity = {
        key: value for key, value in expected_identity.items() if value is not None
    }
    if required_identity:
        if not isinstance(provenance, dict):
            raise ValueError("frozen schedule has no sample provenance")
        mismatches = {
            key: {"expected": value, "observed": provenance.get(key)}
            for key, value in required_identity.items()
            if provenance.get(key) != value
        }
        if mismatches:
            raise ValueError(f"frozen schedule sample identity mismatch: {mismatches}")
    allowed_nonfull = {
        "speca_o2": Action.PREDICT,
        "magcache": Action.REUSE,
        "teacache": Action.REUSE,
        "sencache": Action.REUSE,
        "d2cache": Action.PREDICT,
    }.get(expected_method)
    if allowed_nonfull is not None and any(
        item.action not in {Action.FULL, allowed_nonfull} for item in trace.decisions
    ):
        raise ValueError("frozen schedule violates base-method action ownership")
    return trace


def convert_legacy_frozen_schedule(
    source_jsonl: Path,
    output_json: Path,
    *,
    method: str,
    n: int,
    prompt_index: int,
    prompt_sha256: str,
    seed: int,
    model_revision: str,
    steps: int = 50,
) -> dict[str, Any]:
    """Convert one reviewed FrozenBaseScheduleV2 record without recomputation."""

    if output_json.exists():
        raise ValueError(f"refusing to overwrite {output_json}")
    lines = [line for line in source_jsonl.read_text(encoding="utf-8").splitlines() if line]
    if len(lines) != 1:
        raise ValueError("legacy schedule JSONL must contain exactly one record")
    payload = json.loads(lines[0])
    legacy_method = "speca" if method == "speca_o2" else method
    expected = {
        "schema_version": "2.0",
        "base_cache_id": legacy_method,
        "equivalent_n": n,
        "prompt_index": prompt_index,
        "prompt_sha256": prompt_sha256,
        "seed": seed,
        "model_revision": model_revision,
        "num_inference_steps": steps,
    }
    mismatches = {
        field: {"expected": value, "observed": payload.get(field)}
        for field, value in expected.items()
        if payload.get(field) != value
    }
    if mismatches:
        raise ValueError(f"legacy schedule identity mismatch: {mismatches}")
    decisions = tuple(
        StepDecision(
            step=int(item["step_index"]),
            action=Action(item["mode"]),
            reason=str(item["reason"]),
        )
        for item in payload["decisions"]
    )
    trace = ScheduleTrace(method=method, decisions=decisions)
    if len(trace.decisions) != steps:
        raise ValueError("legacy schedule decision count mismatch")
    allowed_nonfull = {
        "speca_o2": Action.PREDICT,
        "magcache": Action.REUSE,
        "teacache": Action.REUSE,
        "sencache": Action.REUSE,
        "d2cache": Action.PREDICT,
    }[method]
    if any(item.action not in {Action.FULL, allowed_nonfull} for item in trace.decisions):
        raise ValueError("legacy schedule violates base-method action ownership")
    converted = {
        "schema_version": 1,
        "method": method,
        "digest": trace.digest,
        "decisions": [item.as_dict() for item in trace.decisions],
        "provenance": {
            "source_file_sha256": sha256_file(source_jsonl),
            "legacy_schema_version": payload["schema_version"],
            "legacy_schedule_sha256": payload["schedule_sha256"],
            "legacy_base_config_sha256": payload["base_config_sha256"],
            "prompt_index": prompt_index,
            "prompt_sha256": prompt_sha256,
            "seed": seed,
            "model_revision": model_revision,
            "equivalent_n": n,
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_json, converted)
    return converted
