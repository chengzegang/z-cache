"""Keep public planning usable before installing Torch or obtaining weights."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from zcache_dit.cli import build_parser, class_ids, plan_from_args
from zcache_dit.vendor.fusion_weights import FUSION_FUNCTIONS


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BLOCK_GPU_IMPORTS = """
import builtins
import sys
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'torchvision', 'diffusers', 'timm'}:
        raise RuntimeError('unexpected GPU dependency import: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from zcache_dit.cli import main
raise SystemExit(main(sys.argv[1:]))
"""


def invoke(*arguments):
    """Use a fresh process so earlier imports cannot conceal dependencies."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(PACKAGE_ROOT / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", BLOCK_GPU_IMPORTS, *map(str, arguments)],
        text=True, capture_output=True, env=environment, check=False,
    )


@pytest.mark.parametrize("arguments", [("--help",), ("sample", "--help"), ("compare", "--help")])
def test_help_does_not_import_gpu_dependencies(arguments):
    result = invoke(*arguments)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_compare_dry_run_has_one_shared_input_configuration_and_no_files(tmp_path):
    checkpoint = tmp_path / "missing-checkpoint.pt"
    output = tmp_path / "outputs"
    result = invoke("compare", "--checkpoint", checkpoint, "--output", output,
                    "--classes", "207,999,0", "--seed", "17", "--dry-run")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    plan = payload["plan"]
    assert plan["methods"] == ["full", "taylorseer", "zcache"]
    assert plan["classes"] == [207, 999, 0]
    assert plan["seed"] == 17
    assert plan["model"] == "DiT-XL/2"
    assert plan["steps"] == 50
    assert plan["n"] == 6
    assert plan["max_order"] == 1
    assert plan["cfg_scale"] == 1.5
    assert plan["fusion_weight"] == "linear"
    assert not checkpoint.exists()
    assert not output.exists()


@pytest.mark.parametrize("method", ["full", "taylorseer", "zcache"])
def test_sample_method_selection_is_explicit(tmp_path, method):
    result = invoke("sample", "--checkpoint", "missing.pt", "--output", tmp_path / "new",
                    "--method", method, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["plan"]["methods"] == [method]


@pytest.mark.parametrize("command", ["sample", "compare"])
@pytest.mark.parametrize("mode", FUSION_FUNCTIONS)
def test_four_fusion_policies_are_explicit_without_gpu_imports(tmp_path, command, mode):
    output = tmp_path / "not-created"
    result = invoke(command, "--checkpoint", "missing.pt", "--output", output,
                    "--fusion-weight", mode, "--dry-run")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)["plan"]
    assert plan["fusion_weight"] == mode
    assert (plan["steps"], plan["n"], plan["max_order"]) == (50, 6, 1)
    assert not output.exists()


@pytest.mark.parametrize("command", ["sample", "compare"])
@pytest.mark.parametrize("mode", ["log", "legacy-log", "original-linear"])
def test_removed_fusion_names_fail_before_model_loading(tmp_path, command, mode):
    output = tmp_path / "not-created"
    # Omit --dry-run: invalid policies must fail before real execution too.
    result = invoke(command, "--checkpoint", "missing.pt", "--output", output,
                    "--fusion-weight", mode)
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
    assert "unexpected GPU dependency" not in result.stderr
    assert not output.exists()


def test_direct_plan_construction_rejects_removed_fusion_name(tmp_path):
    args = build_parser().parse_args([
        "sample", "--checkpoint", "missing.pt", "--output", str(tmp_path / "not-created")])
    args.fusion_weight = "legacy-log"
    with pytest.raises(ValueError, match="Unknown fusion"):
        plan_from_args(args)


@pytest.mark.parametrize("classes", ["", "1000", "-1", "2.5", "4,,5", "cat"])
def test_invalid_imagenet_classes_fail_before_loading_model(tmp_path, classes):
    result = invoke("sample", "--checkpoint", "missing.pt", "--output", tmp_path / "new",
                    "--classes", classes, "--dry-run")
    assert result.returncode == 2
    assert "unexpected GPU dependency" not in result.stderr
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize(
    "flags", [("--steps", "3"), ("--steps", "1001"), ("--n", "1"), ("--n", "49"),
              ("--cfg-scale", "nan"), ("--cfg-scale", "inf"), ("--cfg-scale", "1"),
              ("--seed", "-1"), ("--seed", str(2**63))],
)
def test_invalid_settings_rejected_before_dependencies(tmp_path, flags):
    result = invoke("sample", "--checkpoint", "missing.pt", "--output", tmp_path / "new",
                    *flags, "--dry-run")
    assert result.returncode == 2
    assert "unexpected GPU dependency" not in result.stderr


def test_local_vae_and_checkpoint_are_preserved_in_plan(tmp_path):
    arguments = build_parser().parse_args(
        ["sample", "--checkpoint", str(tmp_path / "weights.pt"), "--output", str(tmp_path / "out"),
         "--vae", str(tmp_path / "vae"), "--vae-revision", "local-identity", "--eager"]
    )
    plan = plan_from_args(arguments)
    assert plan["vae"] == str(tmp_path / "vae")
    assert plan["vae_revision"] == "local-identity"
    assert plan["compile_taylor_helpers"] is False
    assert class_ids("0,999") == [0, 999]


@pytest.mark.parametrize("command", ["sample", "compare"])
@pytest.mark.parametrize("flags,expected", [([], False), (["--no-force-final-full"], False),
                                            (["--force-final-full"], True)])
def test_cli_records_final_full_policy(command, flags, expected, tmp_path):
    result = invoke(command, "--checkpoint", "unused.pt", "--output", tmp_path / "out",
                    "--dry-run", *flags)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["plan"]["force_final_full"] is expected


@pytest.mark.parametrize("command", ["sample", "compare"])
def test_april_schedule_is_opt_in_and_can_be_planned_without_weights(command, tmp_path):
    common = [command, "--checkpoint", "missing.pt", "--output", tmp_path / "out", "--dry-run"]
    default = json.loads(invoke(*common).stdout)["plan"]
    assert default == json.loads(invoke(*common, "--zcache-schedule", "standard").stdout)["plan"]
    assert default["n"] == 6 and default["fusion_weight"] == "linear"
    assert "schedule_estimate" not in default

    flags = ["--zcache-schedule", "april-2025"]
    assert json.loads(invoke(*common, *flags).stdout)["plan"]["n"] == 6
    plan = json.loads(invoke(*common, *flags, "--n", 7).stdout)["plan"]
    assert (plan["max_order"], plan["warmup_steps"], plan["fusion_weight"]) == (4, 0, "fixed-past-0.33")
    assert plan["schedule_estimate"]["block_flops_per_image"] == 3818159679488
    if command == "compare":
        assert plan["taylorseer_settings"] == {"max_order": 1, "warmup_steps": 1}
    assert not (tmp_path / "out").exists()


def test_april_cannot_silently_override_an_explicit_fusion_policy(tmp_path):
    result = invoke("sample", "--checkpoint", "missing", "--output", tmp_path / "out",
                    "--zcache-schedule", "april-2025", "--fusion-weight", "linear")
    assert result.returncode == 2 and "omit --fusion-weight" in result.stderr
    assert not (tmp_path / "out").exists()
