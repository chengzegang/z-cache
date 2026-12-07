"""Portable CLI with dependency-free help and dry-run planning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ZCACHE_SCHEDULES, resolve_schedule
from .vendor.fusion_weights import FUSION_FUNCTIONS

METHODS = ("full", "taylorseer", "zcache")


def class_ids(value: str) -> list[int]:
    """Parse explicit ImageNet class IDs without fetching label datasets."""
    try:
        result = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("classes must be comma-separated integers") from error
    if not result or any(item < 0 or item >= 1000 for item in result):
        raise argparse.ArgumentTypeError("class IDs must be between 0 and 999")
    return result


def build_parser() -> argparse.ArgumentParser:
    """Build the public interface without importing inference dependencies."""
    parser = argparse.ArgumentParser(description="DiT-XL/2 Full, TaylorSeer, and Z-Cache inference")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--vae", default="stabilityai/sd-vae-ft-ema",
                             help="Hugging Face VAE ID or an existing local directory")
        command.add_argument("--vae-revision", default="f04b2c4b98319346dad8c65879f680b1997b204a")
        command.add_argument("--classes", type=class_ids, default=[207])
        command.add_argument("--image-size", type=int, choices=(256, 512), default=256)
        command.add_argument("--steps", type=int, default=50)
        command.add_argument("--n", type=int, default=6)
        command.add_argument("--zcache-schedule", choices=ZCACHE_SCHEDULES, default="standard",
                             help="Z-Cache sampling schedule (default: standard). "
                                  "Use april-2025 with --n 7 and 50 steps for the historical 3.82 T trajectory.")
        command.add_argument("--fusion-weight", choices=FUSION_FUNCTIONS,
                             help="Fusion policy for the standard Z-Cache schedule (default: linear). "
                                  "The April schedule fixes the past-anchor weight at 0.33.")
        command.add_argument(
            "--force-final-full", action=argparse.BooleanOptionalAction, default=False,
            help="Run a full DDIM update at logical step 0 for cached methods. By default "
                 "standard Z-Cache follows its natural interval; April Z-Cache and TaylorSeer end at step 1.",
        )
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--cfg-scale", type=float, default=1.5)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        command.add_argument("--eager", action="store_true",
                             help="Disable the preserved Taylor helper torch.compile wrappers")
        command.add_argument("--dry-run", action="store_true", help="Print configuration without loading models")
        if name == "sample":
            command.add_argument("--method", choices=METHODS, default="zcache")
    return parser


def plan_from_args(args: argparse.Namespace) -> dict:
    """Return explicit settings while preserving the frozen sampler semantics."""
    import math
    if not 4 <= args.steps <= 1000:
        raise ValueError("steps must be between 4 and 1000")
    if args.n < 2 or args.n >= args.steps - 1:
        raise ValueError("n must satisfy 2 <= n < steps - 1")
    if not math.isfinite(args.cfg_scale) or args.cfg_scale <= 1:
        raise ValueError("cfg-scale must be greater than 1 for this CFG-based XL/2 interface")
    if args.seed < 0 or args.seed >= 2**63:
        raise ValueError("seed must be in [0, 2**63)")
    return resolve_schedule({
        "schema_version": 1,
        "model": "DiT-XL/2",
        "methods": list(METHODS) if args.command == "compare" else [args.method],
        "checkpoint": str(args.checkpoint),
        "vae": args.vae,
        "vae_revision": args.vae_revision,
        "classes": args.classes,
        "image_size": args.image_size,
        "steps": args.steps,
        "n": args.n,
        "seed": args.seed,
        "cfg_scale": args.cfg_scale,
        "device": args.device,
        "dtype": "float32",
        "tf32": True,
        "max_order": 1,
        "warmup_steps": 1,
        "invert_steps": 0,
        "fusion_weight": args.fusion_weight,
        "zcache_schedule": getattr(args, "zcache_schedule", "standard"),
        "force_final_full": getattr(args, "force_final_full", False),
        "compile_taylor_helpers": not args.eager,
        "output": str(args.output),
        "semantics": "actual calls are counted per method",
    })


def main(argv: list[str] | None = None) -> int:
    """Validate first; defer heavyweight imports until real execution."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = plan_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps({"dry_run": True, "plan": plan}, indent=2))
        return 0
    from .runner import run
    result = run(plan)
    print(json.dumps(result, indent=2))
    return 0
