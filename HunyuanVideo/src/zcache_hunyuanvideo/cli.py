# SPDX-License-Identifier: MIT
"""Run the recovered 13B HunyuanVideo legacy Z-Cache sampler.

Help and dry runs need only Python's standard library. The native schedule uses
an explicit future-anchor fusion policy, defaulting to linear. This interface
does not implement Full/Base comparison or claim GPU reproduction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from .observation import ExecutionRecorder
from .fusion_weights import FUSION_FUNCTIONS, make_fusion_weight_fn

DIT_WEIGHT = "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"
VAE_ROOT = "hunyuan-video-t2v-720p/vae"


def sha256_file(path: Path) -> str:
    """Hash files incrementally, including video output and large model shards."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a receipt so interrupted writes remain identifiable."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Validate public parameters before importing any legacy or GPU module."""
    parser = argparse.ArgumentParser(prog="zcache-hunyuanvideo", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="Run the legacy-zcache mode only")
    sample.add_argument("--method", choices=["legacy-zcache"], default="legacy-zcache")
    sample.add_argument("--fusion-weight", choices=FUSION_FUNCTIONS, default="linear",
                        help="Future-anchor policy on the native schedule (default: linear)")
    sample.add_argument("--prompt", required=True)
    sample.add_argument("--model-root", required=True, type=Path, help="Prepared native checkpoint root")
    sample.add_argument("--output", type=Path, help="New output directory; never overwritten")
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--steps", type=int, default=50)
    sample.add_argument("--warmup", type=int, default=3)
    sample.add_argument("--forecast-steps", type=int, default=6)
    sample.add_argument("--max-order", type=int, choices=[1, 2], default=1)
    sample.add_argument("--height", type=int, default=480)
    sample.add_argument("--width", type=int, default=640)
    sample.add_argument("--frames", type=int, default=65)
    sample.add_argument("--fps", type=int, default=24)
    sample.add_argument("--flow-shift", type=float, default=7.0)
    sample.add_argument("--embedded-guidance", type=float, default=6.0)
    sample.add_argument("--cpu-offload", action="store_true")
    sample.add_argument("--dry-run", action="store_true", help="Print settings without importing Torch or reading weights")
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("--prompt must not be blank")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in [0, 2**63)")
    if not 1 <= args.warmup < args.steps:
        parser.error("require 1 <= --warmup < --steps (legacy indices must not be empty)")
    # Retain at least one genuine closed reflection window. Larger intervals can
    # fall entirely into the legacy non-reflecting suffix and mislabel the run.
    if args.forecast_steps < 2 or args.steps - args.warmup - 1 <= 2 * args.forecast_steps:
        parser.error("--forecast-steps must be >= 2 and leave a closed legacy reflection window")
    if any(size <= 0 or size % 16 for size in (args.height, args.width)):
        parser.error("--height and --width must be positive multiples of 16")
    if args.frames < 5 or (args.frames - 1) % 4:
        parser.error("--frames must be at least 5 and equal 4*k+1")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if not math.isfinite(args.flow_shift) or args.flow_shift <= 0:
        parser.error("--flow-shift must be finite and positive")
    if not math.isfinite(args.embedded_guidance) or args.embedded_guidance < 0:
        parser.error("--embedded-guidance must be finite and nonnegative")
    if not args.dry_run and args.output is None:
        parser.error("--output is required for generation")
    if args.output is not None and args.output.exists():
        parser.error("--output must not already exist")
    args.model_root = args.model_root.expanduser().resolve()
    if args.output is not None:
        args.output = args.output.expanduser().resolve()
    return args


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Describe configuration only; no estimated count is represented as observed."""
    make_fusion_weight_fn(args.fusion_weight, args.max_order)
    return {
        "schema": "zcache.hunyuanvideo.legacy-run.v1",
        "method": "legacy-zcache",
        "validation_status": "legacy port; GPU execution not yet independently validated",
        "model_root": str(args.model_root),
        "dit_weight": str(args.model_root / DIT_WEIGHT),
        "prompt": args.prompt,
        "seed": args.seed,
        "generation": {"steps": args.steps, "height": args.height, "width": args.width,
                       "frames": args.frames, "fps": args.fps, "precision": "bf16",
                       "vae_precision": "fp16", "cfg_scale": 1.0,
                       "embedded_guidance_scale": args.embedded_guidance,
                       "flow_shift": args.flow_shift, "flow_reverse": True,
                       "cpu_offload": args.cpu_offload},
        "cache": {"num_steps_before_cache": args.warmup, "forecast_steps": args.forecast_steps,
                  "invert_steps": 0, "max_order": args.max_order, "fusion_weight": args.fusion_weight,
                  "test_latency": False, "test_flops": False},
        "timing_scope": "cold predict call including conditioning, denoising and VAE decoding; not a latency benchmark",
    }


def validate_model_root(root: Path) -> dict[str, Any]:
    """Require native weight layout without pretending filenames prove identity."""
    required = [DIT_WEIGHT, f"{VAE_ROOT}/config.json", f"{VAE_ROOT}/pytorch_model.pt"]
    for encoder in ("text_encoder", "text_encoder_2"):
        required.extend([f"{encoder}/config.json", f"{encoder}/tokenizer_config.json"])
        directory = root / encoder
        indices = [directory / name for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")]
        index = next((path for path in indices if path.is_file()), None)
        if index is not None:
            # A single surviving shard is not a complete local model. Require
            # every filename declared by the Transformers shard index.
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"empty or invalid weight index in {encoder}")
            names = set(weight_map.values())
            if any(not isinstance(name, str) or Path(name).name != name for name in names):
                raise ValueError(f"invalid shard filename in {encoder}")
            required.extend(f"{encoder}/{name}" for name in names)
        else:
            single = next((name for name in ("model.safetensors", "pytorch_model.bin")
                           if (directory / name).is_file()), None)
            if single is None:
                raise ValueError(f"missing model weights or shard index in {encoder}")
            required.append(f"{encoder}/{single}")
        if encoder == "text_encoder_2":
            # The native implementation uses CLIPTokenizer, not its fast
            # variant, so tokenizer.json alone is insufficient for CLIP.
            required.extend([f"{encoder}/vocab.json", f"{encoder}/merges.txt"])
        elif not ((directory / "tokenizer.json").is_file() or (directory / "tokenizer.model").is_file()):
            raise ValueError(f"missing tokenizer vocabulary in {encoder}")
    for relative in required:
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"required nonempty native model file is missing: {relative}")
    encoder_config = json.loads((root / "text_encoder/config.json").read_text(encoding="utf-8"))
    if encoder_config.get("model_type") != "llama":
        raise ValueError("text_encoder must be the preprocessed Llama language model, not the full LLaVA model")
    rows = []
    for component in ("hunyuan-video-t2v-720p", "text_encoder", "text_encoder_2"):
        for path in sorted((root / component).rglob("*")):
            if path.is_file():
                row = {"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size}
                if path.suffix == ".json":
                    row["sha256"] = sha256_file(path)
                rows.append(row)
    return {"identity_kind": "file inventory with JSON hashes; weight bytes are not attested",
            "files": rows}


def _load_backend(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    """Bind all legacy paths before imports; do not reuse a different model root."""
    loaded = sys.modules.get("hyvideo.constants")
    if loaded is not None and Path(loaded.MODEL_BASE).resolve() != args.model_root:
        raise RuntimeError("hyvideo was imported with another MODEL_BASE; start a fresh process")
    os.environ["MODEL_BASE"] = str(args.model_root)
    # This runner consumes a complete local snapshot and never fetches weights.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import flash_attn
    from hyvideo import config
    from hyvideo.inference import HunyuanVideoSampler
    from hyvideo.utils.file_utils import save_videos_grid

    if not torch.cuda.is_available():
        raise RuntimeError("legacy HunyuanVideo generation requires CUDA")
    if not callable(getattr(flash_attn, "flash_attn_varlen_func", None)):
        raise RuntimeError("FlashAttention v2 with flash_attn_varlen_func is required")
    # Build native defaults without consuming the public runner's sys.argv.
    parser = argparse.ArgumentParser(add_help=False)
    for builder in (config.add_network_args, config.add_extra_models_args,
                    config.add_denoise_schedule_args, config.add_inference_args,
                    config.add_parallel_args):
        parser = builder(parser)
    native = config.sanity_check_args(parser.parse_args([]))
    native.model_base = str(args.model_root)
    native.dit_weight = str(args.model_root / DIT_WEIGHT)
    native.precision = "bf16"
    native.vae_precision = "fp16"
    native.flow_reverse = True
    native.flow_shift = args.flow_shift
    native.use_cpu_offload = args.cpu_offload
    native.use_fp8 = False
    native.ulysses_degree = native.ring_degree = 1
    native.test_latency = native.test_flops = False
    sampler = HunyuanVideoSampler.from_pretrained(args.model_root, args=native, device="cuda")
    return torch, sampler, save_videos_grid


def execute(args: argparse.Namespace, recorder: ExecutionRecorder, video: Path) -> dict[str, Any]:
    """Run one native call while recording actual transformer/scheduler execution."""
    torch, sampler, save_video = _load_backend(args)
    packages = {}
    for package in ("torch", "torchvision", "diffusers", "transformers", "accelerate", "flash-attn", "numpy"):
        packages[package] = metadata.version(package)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode(), recorder.attach(sampler.pipeline):
        outputs = sampler.predict(
            prompt=args.prompt, height=args.height, width=args.width, video_length=args.frames,
            seed=args.seed, infer_steps=args.steps, guidance_scale=1.0,
            embedded_guidance_scale=args.embedded_guidance, flow_shift=args.flow_shift,
            num_videos_per_prompt=1, batch_size=1, num_steps_before_cache=args.warmup,
            forecast_steps=args.forecast_steps, invert_steps=0, merge_weight=1.0,
            max_order=args.max_order, sin_weight=False, test_flops=False, test_latency=False,
            fusion_weight=args.fusion_weight,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    recorder.validate_completed()
    if recorder.counts["transformer_taylor_completed"] <= 0 or not any(
        event["merge_features"] for event in recorder.events
    ):
        raise RuntimeError("no Taylor or merged-feature execution was observed in legacy-zcache mode")
    samples = outputs["samples"]
    expected = (1, 3, args.frames, args.height, args.width)
    if tuple(samples.shape) != expected or not bool(torch.isfinite(samples).all().item()):
        raise RuntimeError(f"nonfinite or unexpected decoded video tensor; expected {expected}")
    if outputs["seeds"] != [args.seed]:
        raise RuntimeError("native sampler returned a different seed")
    if outputs["fusion_weight"] != args.fusion_weight:
        raise RuntimeError("native sampler returned a different fusion policy")
    save_video(samples, str(video), fps=args.fps)
    return {"packages": packages, "torch_cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(), "observed_seed": outputs["seeds"][0],
            "decoded_shape": list(samples.shape), "predict_seconds": elapsed,
            "fusion_weight": outputs["fusion_weight"]}


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Keep failed and complete receipts distinct, including partial counters."""
    plan = build_plan(args)
    if args.dry_run:
        return plan
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", plan)
    write_json(output / "summary.json", {"status": "running"})
    recorder = ExecutionRecorder()
    try:
        model = validate_model_root(args.model_root)
        write_json(output / "model-inventory.json", model)
        info = execute(args, recorder, output / "video.mp4")
        recorder.validate_completed()
        video = output / "video.mp4"
        if not video.is_file() or video.stat().st_size == 0:
            raise RuntimeError("video encoder produced no nonempty video.mp4")
        write_json(output / "execution.json", recorder.as_dict())
        result = {"status": "complete", "method": "legacy-zcache", "seed": args.seed,
                  "fusion_weight": args.fusion_weight,
                  "completed_at": datetime.now(timezone.utc).isoformat(),
                  "video": "video.mp4", "video_sha256": sha256_file(video),
                  "execution": recorder.as_dict(), "runtime": info,
                  "scope": "single legacy video generation; not Full/Base comparison or paper reproduction"}
        write_json(output / "summary.json", result)
        files = sorted(path for path in output.iterdir() if path.is_file())
        (output / "SHA256SUMS").write_text(
            "".join(f"{sha256_file(path)}  {path.name}\n" for path in files), encoding="utf-8")
        return result
    except BaseException as error:
        write_json(output / "execution.json", recorder.as_dict())
        write_json(output / "summary.json", {"status": "failed", "error_type": type(error).__name__,
                                             "error": str(error), "fusion_weight": args.fusion_weight,
                                             "execution": recorder.as_dict()})
        raise


def main(argv: list[str] | None = None) -> int:
    """Return a nonzero command status for any failed generation."""
    args = parse_args(argv)
    try:
        result = run(args)
    except Exception as error:
        print(f"zcache-hunyuanvideo: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
