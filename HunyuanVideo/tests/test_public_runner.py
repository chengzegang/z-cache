# SPDX-License-Identifier: MIT
"""CPU tests for boundaries and real observation behavior, never GPU claims."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from zcache_hunyuanvideo import cli
from zcache_hunyuanvideo.fusion_weights import FUSION_FUNCTIONS
from zcache_hunyuanvideo.observation import ExecutionRecorder


def arguments(tmp_path: Path, *extra: str) -> list[str]:
    return ["sample", "--model-root", str(tmp_path / "weights"),
            "--prompt", "A cat walks on grass.", *extra]


def model_fixture(root: Path) -> None:
    """Build layout sentinels, not real or usable neural-network weights."""
    for relative in (cli.DIT_WEIGHT, f"{cli.VAE_ROOT}/pytorch_model.pt"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture only")
    (root / cli.VAE_ROOT / "config.json").write_text("{}")
    for name in ("text_encoder", "text_encoder_2"):
        directory = root / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps({"model_type": "llama" if name == "text_encoder" else "clip"}))
        (directory / "tokenizer_config.json").write_text("{}")
        (directory / "tokenizer.json").write_text("{}")
        if name == "text_encoder_2":
            (directory / "vocab.json").write_text("{}")
            (directory / "merges.txt").write_text("#version: 0.2\n")
        (directory / "model.safetensors").write_bytes(b"test fixture only")


def test_help_and_dry_run_import_only_standard_library(tmp_path: Path) -> None:
    code = """
import builtins, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'hyvideo','torch','torchvision','numpy','diffusers','transformers','flash_attn','zcache_dit','zcache_flux'}:
        raise AssertionError('heavy import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from zcache_hunyuanvideo.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    cases = [["--help"], arguments(tmp_path, "--dry-run")]
    cases.extend(arguments(tmp_path, "--dry-run", "--fusion-weight", mode) for mode in FUSION_FUNCTIONS)
    for argv in cases:
        result = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True,
                                text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        assert result.returncode == 0, result.stderr
    assert not (tmp_path / "weights").exists()


@pytest.mark.parametrize("extra", [
    ["--warmup", "50"], ["--warmup", "0"], ["--forecast-steps", "0"],
    ["--forecast-steps", "1"], ["--forecast-steps", "25"], ["--frames", "64"],
    ["--frames", "1"], ["--height", "481"], ["--seed", "-1"],
    ["--flow-shift", "nan"], ["--embedded-guidance", "inf"],
    ["--method", "full"], ["--test-latency"], ["--test-flops"], ["--invert-steps", "1"],
    ["--fusion-weight", "log"], ["--fusion-weight", "legacy-log"],
])
def test_invalid_or_unsupported_parameters_fail_before_import(tmp_path: Path, extra: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        cli.parse_args(arguments(tmp_path, "--dry-run", *extra))
    assert error.value.code == 2


def test_dry_run_is_explicit_legacy_configuration(tmp_path: Path) -> None:
    plan = cli.run(cli.parse_args(arguments(tmp_path, "--dry-run")))
    assert plan["method"] == "legacy-zcache"
    assert plan["cache"]["fusion_weight"] == "linear"
    assert plan["cache"]["test_latency"] is False
    assert plan["cache"]["test_flops"] is False
    assert "counts" not in plan


def test_model_layout_and_inventory_do_not_claim_weight_hashes(tmp_path: Path) -> None:
    root = tmp_path / "weights"
    model_fixture(root)
    result = cli.validate_model_root(root)
    assert "not attested" in result["identity_kind"]
    weights = [row for row in result["files"] if row["path"].endswith((".pt", ".safetensors"))]
    assert weights and all("sha256" not in row for row in weights)
    (root / "text_encoder/config.json").write_text('{"model_type":"llava"}')
    with pytest.raises(ValueError, match="preprocessed"):
        cli.validate_model_root(root)


def test_missing_native_weight_fails_with_failed_receipt(tmp_path: Path) -> None:
    root = tmp_path / "weights"
    model_fixture(root)
    (root / cli.DIT_WEIGHT).unlink()
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="missing"):
        cli.run(cli.parse_args(arguments(tmp_path, "--output", str(output))))
    assert json.loads((output / "summary.json").read_text())["status"] == "failed"
    assert not (output / "SHA256SUMS").exists()


def test_missing_encoder_shard_is_rejected(tmp_path: Path) -> None:
    model_fixture(tmp_path / "weights")
    encoder = tmp_path / "weights/text_encoder"
    (encoder / "model.safetensors").unlink()
    (encoder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "layer1": "model-00001-of-00002.safetensors", "layer2": "model-00002-of-00002.safetensors"}}))
    (encoder / "model-00001-of-00002.safetensors").write_bytes(b"fixture shard")
    with pytest.raises(ValueError, match="model-00002"):
        cli.validate_model_root(tmp_path / "weights")


def test_clip_slow_tokenizer_requires_merges(tmp_path: Path) -> None:
    model_fixture(tmp_path / "weights")
    (tmp_path / "weights/text_encoder_2/merges.txt").unlink()
    with pytest.raises(ValueError, match="merges.txt"):
        cli.validate_model_root(tmp_path / "weights")


def test_existing_output_never_overwritten(tmp_path: Path) -> None:
    marker = tmp_path / "keep"
    marker.write_text("original")
    with pytest.raises(SystemExit):
        cli.parse_args(arguments(tmp_path, "--output", str(tmp_path)))
    assert marker.read_text() == "original"


class FakeTransformer:
    """A hook-capable callable exercises observation without simulating math."""

    def __init__(self) -> None:
        self.pre = []
        self.post = []

    def register_forward_pre_hook(self, callback, *, with_kwargs):
        assert with_kwargs
        self.pre.append(callback)
        return SimpleNamespace(remove=lambda: self.pre.remove(callback))

    def register_forward_hook(self, callback, *, with_kwargs):
        assert with_kwargs
        self.post.append(callback)
        return SimpleNamespace(remove=lambda: self.post.remove(callback))

    def __call__(self, *, cache_dict):
        kwargs = {"cache_dict": cache_dict}
        for callback in self.pre:
            callback(self, (), kwargs)
        if cache_dict.get("fail"):
            raise RuntimeError("observed failure")
        for callback in self.post:
            callback(self, (), kwargs, 1)
        return 1


class FakeScheduler:
    def step(self, value):
        return value + 1


class FakePipeline:
    def __init__(self):
        self.transformer = FakeTransformer()
        self.scheduler = FakeScheduler()

    def _predict_latents(self, *, cache_dict):
        return self.scheduler.step(self.transformer(cache_dict=cache_dict))


def cache_state(step=49, *, fail=False):
    return {"step": step, "type": "full", "merge_features": False,
            "update_merged_features": False, "fail": fail, "fusion_weight": "linear"}


def test_observation_counts_real_calls_and_removes_instance_overrides() -> None:
    pipeline = FakePipeline()
    recorder = ExecutionRecorder()
    with recorder.attach(pipeline):
        assert pipeline._predict_latents(cache_dict=cache_state()) == 2
    recorder.validate_completed()
    assert recorder.counts["transformer_full_completed"] == 1
    assert recorder.counts["scheduler_completed"] == 1
    assert recorder.events[0]["legacy_step_index"] == 49
    assert recorder.events[0]["fusion_weight"] == "linear"
    assert recorder.events[0]["future_weight"] is None
    assert not pipeline.transformer.pre and not pipeline.transformer.post
    assert "step" not in vars(pipeline.scheduler)
    assert "_predict_latents" not in vars(pipeline)
    pipeline._predict_latents(cache_dict=cache_state())
    assert recorder.counts["scheduler_completed"] == 1


def test_failing_forward_leaves_partial_observations_and_restores_hooks() -> None:
    pipeline = FakePipeline()
    recorder = ExecutionRecorder()
    with pytest.raises(RuntimeError, match="observed failure"), recorder.attach(pipeline):
        pipeline._predict_latents(cache_dict=cache_state(fail=True))
    assert recorder.counts["transformer_started"] == 1
    assert recorder.counts["transformer_completed"] == 0
    assert recorder.events[0]["status"] == "started"
    assert not pipeline.transformer.pre and not pipeline.transformer.post
    with pytest.raises(RuntimeError, match="incomplete"):
        recorder.validate_completed()


def test_native_scheduler_replacement_is_observed_and_each_object_restored() -> None:
    pipeline = FakePipeline()
    original_scheduler = pipeline.scheduler
    replacement = FakeScheduler()
    replacement.step = lambda value: value + 9
    original_override = replacement.step
    recorder = ExecutionRecorder()
    with recorder.attach(pipeline):
        # HunyuanVideoSampler.predict replaces this object before denoising.
        pipeline.scheduler = replacement
        assert pipeline._predict_latents(cache_dict=cache_state()) == 10
        pipeline.scheduler = FakeScheduler()
        assert pipeline._predict_latents(cache_dict=cache_state()) == 2
    recorder.validate_completed()
    assert recorder.counts["scheduler_completed"] == 2
    assert "step" not in vars(original_scheduler)
    assert replacement.step is original_override
    assert "step" not in vars(pipeline.scheduler)


def test_run_seals_observed_execution_and_video_hash(monkeypatch, tmp_path: Path) -> None:
    model_fixture(tmp_path / "weights")
    def execute(_args, recorder, video):
        pipeline = FakePipeline()
        with recorder.attach(pipeline):
            pipeline._predict_latents(cache_dict=cache_state())
        video.write_bytes(b"test video sentinel")
        return {"test_double": True}
    monkeypatch.setattr(cli, "execute", execute)
    output = tmp_path / "run"
    result = cli.run(cli.parse_args(arguments(tmp_path, "--output", str(output))))
    assert result["status"] == "complete"
    assert result["fusion_weight"] == "linear"
    assert result["execution"]["counts"]["transformer_completed"] == 1
    assert result["video_sha256"] == hashlib.sha256(b"test video sentinel").hexdigest()
    for line in (output / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert cli.sha256_file(output / name) == digest


def test_stale_imported_model_root_is_rejected_before_gpu_import(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "hyvideo.constants", SimpleNamespace(MODEL_BASE=str(tmp_path / "old")))
    with pytest.raises(RuntimeError, match="fresh process"):
        cli._load_backend(cli.parse_args(arguments(tmp_path, "--dry-run")))


def test_all_legacy_internal_imports_resolve_in_installed_package() -> None:
    # Locate through the lightweight package spec, without importing torch.
    import importlib.util
    spec = importlib.util.find_spec("hyvideo")
    assert spec is not None and spec.origin
    package = Path(spec.origin).parent
    for path in package.rglob("*.py"):
        parts = ["hyvideo", *path.relative_to(package).with_suffix("").parts]
        context = parts[:-1]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                module = context[:len(context) - node.level + 1] + (node.module.split(".") if node.module else [])
            elif node.module and node.module.startswith("hyvideo"):
                module = node.module.split(".")
            else:
                continue
            target = package.parent.joinpath(*module)
            assert target.with_suffix(".py").is_file() or (target / "__init__.py").is_file(), (path, module)


def test_imported_source_hashes_match_manifest() -> None:
    import importlib.util
    package = Path(importlib.util.find_spec("hyvideo").origin).parent
    wrapper = Path(importlib.util.find_spec("zcache_hunyuanvideo").origin).parent
    manifest = wrapper / "source_manifest.json"
    if not manifest.is_file():
        manifest = Path(__file__).resolve().parents[1] / "SOURCE_MANIFEST.json"
    data = json.loads(manifest.read_text())
    assert data["upstream_revision"] is None
    declared = set()
    for row in data["files"]:
        if not row["path"].startswith("src/hyvideo/"):
            continue
        relative = row["path"].removeprefix("src/hyvideo/")
        declared.add(relative)
        assert cli.sha256_file(package / relative) == row["imported_sha256"], relative
    assert declared == {path.relative_to(package).as_posix() for path in package.rglob("*.py")}
