"""CPU checks for public CLI boundaries and matched-run isolation."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from zcache_flux import cli
from zcache_flux.schedules import build_schedule
from zcache_flux.taylor import FUSION_WEIGHTS


def test_help_and_dry_run_do_not_import_gpu_stack(tmp_path: Path) -> None:
    """Import interception catches future accidental eager GPU dependencies."""

    code = """
import builtins, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'diffusers', 'transformers', 'accelerate'}:
        raise AssertionError('GPU dependency imported: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from zcache_flux.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    cases = [["--help"], ["compare", "--prompt", "test", "--dry-run"]]
    cases.extend([command, "--prompt", "test", "--dry-run", "--fusion-weight", mode]
                 for command in ("sample", "compare") for mode in sorted(FUSION_WEIGHTS))
    for arguments in cases:
        completed = subprocess.run(
            [sys.executable, "-c", code, *arguments],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            check=False,
        )
        assert completed.returncode == 0, completed.stderr


def test_compare_defaults_are_canonical() -> None:
    plan = cli.build_plan(cli.parse_args(["compare", "--prompt", "test", "--dry-run"]))
    assert plan["model"]["requested_revision"] == cli.DEFAULT_REVISION
    assert [arm["schedule"]["counts"]["FULL"] for arm in plan["arms"]] == [50, 10, 10, 8, 8]
    assert plan["arms"][1]["schedule"]["digest"] == plan["arms"][2]["schedule"]["digest"]
    for arm in plan["arms"]:
        assert arm["method_config"]["fusion_weight"] == "linear"
        assert arm["method_config"]["endpoint_diagnostic"] == "off"


@pytest.mark.parametrize("command", ["sample", "compare"])
@pytest.mark.parametrize("mode", ["log", "legacy-log", "original-linear", "unknown"])
def test_unsupported_fusion_names_fail_during_parsing(command, mode) -> None:
    with pytest.raises(SystemExit) as error:
        cli.parse_args([command, "--prompt", "test", "--dry-run", "--fusion-weight", mode])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--n", "0"],
        ["--n", "6", "6"],
        ["--steps", "3"],
        ["--seed", "-1"],
        ["--height", "1023"],
        ["--width", "0"],
        ["--guidance", "nan"],
        ["--max-sequence-length", "513"],
        ["--device", "cpu"],
    ],
)
def test_invalid_configuration_fails_before_gpu_import(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["compare", "--prompt", "test", "--dry-run", *arguments])
    assert error.value.code == 2


def test_output_directory_is_required_and_never_overwritten(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(["sample", "--prompt", "test"])
    marker = tmp_path / "preserve.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.parse_args(["sample", "--prompt", "test", "--output", str(tmp_path)])
    assert marker.read_text(encoding="utf-8") == "keep"


@dataclass
class FakeTensor:
    """Tiny mutable latent double that makes accidental sharing observable."""

    value: int

    def clone(self) -> FakeTensor:
        return FakeTensor(self.value)


@dataclass
class FakePrepared:
    latent: FakeTensor
    timesteps: tuple[int, ...]
    model_kwargs: dict
    initial_latent_sha256: str


def _fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_at: int | None = None,
    disable_reflection: bool = False,
):
    """Exercise real orchestration and receipts while replacing only inference."""

    calls: list[dict] = []
    pipeline = SimpleNamespace(scheduler={"start": 0})
    prepare_count = []

    def prepare(_pipeline, **kwargs):
        prepare_count.append(kwargs)
        return FakePrepared(
            FakeTensor(7), tuple(range(kwargs["num_steps"])), {"nested": {"value": 0}}, "7"
        )

    def execute(current_pipeline, prepared, method):
        assert current_pipeline.scheduler == {"start": 0}
        assert prepared.latent.value == 7
        assert prepared.model_kwargs == {"nested": {"value": 0}}
        calls.append({"config": method, "prepared": copy.deepcopy(prepared)})
        if fail_at == len(calls):
            raise RuntimeError("deliberate inference failure")
        # Each next arm must get fresh containers even when a backend mutates
        # its scheduler, input latent, and nested conditioning dictionary.
        current_pipeline.scheduler["start"] = 99
        prepared.latent.value = 99
        prepared.model_kwargs["nested"]["value"] = 99
        schedule = build_schedule(
            method.method, steps=len(prepared.timesteps), n=method.n,
            force_final_full=method.force_final_full,
        )
        anchors = [item.step for item in schedule.decisions if item.action.value == "FULL"]
        windows = (
            tuple((a, b) for a, b in zip(anchors, anchors[1:], strict=False) if b - a > 1)
            if method.z_enabled and not disable_reflection
            else ()
        )
        result = SimpleNamespace(
            primary_counts=schedule.counts,
            hook_counts={},
            reflected_windows=windows,
            scheduler_calls=len(prepared.timesteps) + sum(b - a for a, b in windows),
        )
        return FakeTensor(100 + len(calls)), result

    class Image:
        size = (1024, 1024)

        def save(self, path, *, format):
            assert format == "PNG"
            Path(path).write_bytes(b"synthetic-test-image")

    runtime = SimpleNamespace(
        prepare_generation=prepare,
        run_prepared=execute,
        decode_latent=lambda *args, **kwargs: Image(),
        tensor_sha256=lambda tensor: str(tensor.value),
    )
    torch = SimpleNamespace(
        inference_mode=nullcontext,
        cuda=SimpleNamespace(synchronize=lambda: None),
        isfinite=lambda tensor: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)),
    )
    monkeypatch.setattr(cli, "_runtime_api", lambda: (runtime, torch))
    monkeypatch.setattr(
        cli,
        "_load_pipeline",
        lambda *args: (
            pipeline,
            {"model": {"content_sha256": "model-hash"}, "runtime": {"test_double": True}},
        ),
    )
    return calls, prepare_count


def test_comparison_reuses_initial_noise_and_isolates_mutable_state(monkeypatch, tmp_path) -> None:
    calls, prepare_count = _fake_runtime(monkeypatch)
    output = tmp_path / "new-run"
    summary = cli.run(cli.parse_args(["compare", "--prompt", "test", "--output", str(output)]))
    assert len(prepare_count) == 1
    assert len(calls) == 5
    assert summary["status"] == "complete"
    assert {record["initial_latent_sha256"] for record in summary["records"]} == {"7"}
    assert [record["counts"]["replay_steps"] for record in summary["records"]] == [0, 0, 42, 0, 40]
    assert len((output / "samples.jsonl").read_text().splitlines()) == 5
    assert (output / "SHA256SUMS").is_file()
    assert (
        json.loads((output / "manifest.json").read_text())["model"]["requested_revision"]
        == cli.DEFAULT_REVISION
    )


@pytest.mark.parametrize("command", ["sample", "compare"])
def test_force_final_full_reaches_plan_and_receipt(command, monkeypatch, tmp_path) -> None:
    _fake_runtime(monkeypatch)
    arguments = [command, "--prompt", "test", "--n", "6"]
    default = cli.run(cli.parse_args([*arguments, "--dry-run"]))
    explicit_off = cli.run(cli.parse_args([*arguments, "--no-force-final-full", "--dry-run"]))
    assert default == explicit_off
    forced = cli.run(cli.parse_args([*arguments, "--force-final-full", "--dry-run"]))
    generation = [*arguments, "--force-final-full", "--output", str(tmp_path / "run")]
    result = cli.run(cli.parse_args(generation))
    arms = zip(default["arms"], forced["arms"], result["records"], strict=True)
    for original, plan, record in arms:
        assert record["method_config"]["force_final_full"] is True
        assert record["schedule"] == plan["schedule"]
        assert record["schedule"]["decisions"][:-1] == original["schedule"]["decisions"][:-1]
        if record["name"] == "full":
            assert record["schedule"]["digest"] == original["schedule"]["digest"]
            continue
        assert record["schedule"]["decisions"][-1] == {
            "step": 49, "action": "FULL", "reason": "forced_final_full",
        }
        assert record["counts"]["primary"] == {"FULL": 11, "REUSE": 0, "PREDICT": 39}
        if record["method_config"]["z_enabled"]:
            assert record["reflected_windows"][-1] == (44, 49)
            assert record["counts"]["scheduler_calls"] == 97
    if command == "compare":
        assert forced["arms"][1]["schedule"] == forced["arms"][2]["schedule"]


def test_adjacent_final_anchor_has_no_replay(monkeypatch, tmp_path) -> None:
    # Four steps leave no predictor between warmup anchor 2 and forced anchor 3.
    _fake_runtime(monkeypatch)
    args = cli.parse_args([
        "sample", "--method", "zcache", "--prompt", "test", "--steps", "4",
        "--force-final-full", "--output", str(tmp_path / "short"),
    ])
    record = cli.run(args)["records"][0]
    assert record["reflected_windows"] == ()
    assert record["counts"]["primary"]["FULL"] == record["counts"]["scheduler_calls"] == 4


def test_failed_arm_cannot_produce_complete_summary(monkeypatch, tmp_path) -> None:
    _fake_runtime(monkeypatch, fail_at=2)
    output = tmp_path / "failed-run"
    args = cli.parse_args(["compare", "--prompt", "test", "--output", str(output)])
    with pytest.raises(RuntimeError, match="deliberate inference failure"):
        cli.run(args)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["completed_arms"] == 1
    assert not (output / "SHA256SUMS").exists()


def test_missing_reflection_cannot_pass_with_consistent_scheduler_count(
    monkeypatch, tmp_path
) -> None:
    """A backend that silently behaves like Base must fail the +Z receipt."""

    _fake_runtime(monkeypatch, disable_reflection=True)
    output = tmp_path / "missing-reflection"
    args = cli.parse_args(["compare", "--prompt", "test", "--output", str(output)])
    with pytest.raises(RuntimeError, match="reflection windows differ"):
        cli.run(args)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["completed_arms"] == 2
    assert not (output / "SHA256SUMS").exists()


def test_local_model_identity_detects_weight_changes(tmp_path: Path) -> None:
    (tmp_path / "model_index.json").write_text("{}")
    for name in cli._COMPONENTS:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text("{}")
    weight = tmp_path / "transformer" / "weights.safetensors"
    weight.write_bytes(b"one")
    first = cli._model_identity(tmp_path, repository=None, revision=None)
    weight.write_bytes(b"two")
    second = cli._model_identity(tmp_path, repository=None, revision=None)
    assert first["content_sha256"] != second["content_sha256"]
    assert all(not Path(row["path"]).is_absolute() for row in second["files"])
