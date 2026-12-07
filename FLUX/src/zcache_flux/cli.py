"""Public, single-GPU FLUX generation and matched-comparison commands.

Argument parsing and dry runs deliberately use only the standard library and
CPU-only contracts. The pinned GPU stack is imported only for actual inference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .artifacts import canonical_json_bytes, digest_json, sha256_file, write_json
from .schedules import build_schedule
from .taylor import FUSION_WEIGHTS
from .types import MethodConfig

DEFAULT_MODEL = "black-forest-labs/FLUX.1-dev"
DEFAULT_REVISION = "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21"
_COMPONENTS = (
    "scheduler",
    "text_encoder",
    "text_encoder_2",
    "tokenizer",
    "tokenizer_2",
    "transformer",
    "vae",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate public arguments without importing GPU libraries."""

    parser = argparse.ArgumentParser(prog="zcache", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "compare"):
        help_text = "Generate one image" if name == "sample" else "Compare Full/Base/+Z images"
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--prompt", required=True)
        sub.add_argument(
            "--model", default=DEFAULT_MODEL, help="Hugging Face ID or local pipeline directory"
        )
        sub.add_argument(
            "--revision", help="Model revision; defaults to the pinned commit for FLUX.1-dev"
        )
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--fusion-weight", choices=sorted(FUSION_WEIGHTS), default="linear",
                         help="Future-anchor policy for +Z reflection (default: linear)")
        sub.add_argument("--steps", type=int, default=50)
        sub.add_argument(
            "--force-final-full", action=argparse.BooleanOptionalAction, default=False,
            help="Use FULL for a predicted last primary step (default: off)",
        )
        sub.add_argument("--height", type=int, default=1024)
        sub.add_argument("--width", type=int, default=1024)
        sub.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
        sub.add_argument("--guidance", type=float, default=3.5)
        sub.add_argument("--max-sequence-length", type=int, default=512)
        sub.add_argument("--device", default="cuda", help="cuda or cuda:INDEX")
        sub.add_argument("--output", type=Path, help="New run directory (must not already exist)")
        sub.add_argument(
            "--local-files-only", action="store_true", help="Never download model files"
        )
        sub.add_argument(
            "--dry-run",
            action="store_true",
            help="Print configuration and schedules without loading a model",
        )
        if name == "sample":
            sub.add_argument("--method", choices=("full", "taylorseer", "zcache"), default="zcache")
            sub.add_argument("--n", type=int, default=6)
        else:
            sub.add_argument(
                "--n", type=int, nargs="+", default=[6, 8], help="One or more cache intervals"
            )
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("--prompt must not be blank")
    if args.steps < 4:
        parser.error("--steps must be at least 4")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in [0, 2**63)")
    if any(size <= 0 or size % 16 for size in (args.height, args.width)):
        parser.error("--height and --width must be positive multiples of 16")
    if not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("--guidance must be finite and nonnegative")
    if not 1 <= args.max_sequence_length <= 512:
        parser.error("--max-sequence-length must be between 1 and 512")
    if not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        parser.error("--device must be cuda or cuda:INDEX")
    intervals = [args.n] if args.command == "sample" else args.n
    if any(n <= 0 for n in intervals) or len(intervals) != len(set(intervals)):
        parser.error("--n values must be positive and unique")
    if args.output is None and not args.dry_run:
        parser.error("--output is required for generation")
    if args.output is not None and args.output.exists():
        parser.error("--output must not already exist")
    return args


def _arms(args: argparse.Namespace) -> list[tuple[str, MethodConfig]]:
    """Choose public methods with first-order settings and the selected fusion policy."""

    def arm(method: str, n: int) -> tuple[str, MethodConfig]:
        config = MethodConfig(
            method="full" if method == "full" else "taylorseer",
            n=n,
            z_enabled=method == "zcache",
            fusion_weight=args.fusion_weight,
            force_final_full=getattr(args, "force_final_full", False),
        )
        return ("full" if method == "full" else f"{method}-n{n}"), config

    if args.command == "sample":
        return [arm(args.method, args.n)]
    return [arm("full", 1)] + [
        arm(method, n) for n in args.n for method in ("taylorseer", "zcache")
    ]


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Return an entirely CPU-derived execution plan for inspection and tests."""

    revision = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else None)
    return {
        "schema": "zcache.public-run.v1",
        "command": args.command,
        "prompt": args.prompt,
        "seed": args.seed,
        "steps": args.steps,
        "height": args.height,
        "width": args.width,
        "dtype": args.dtype,
        "guidance_scale": args.guidance,
        "max_sequence_length": args.max_sequence_length,
        "device": args.device,
        "model": {"source": args.model, "requested_revision": revision},
        "code": {
            path.name: sha256_file(path) for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "timing_scope": "cold single-run diagnostics; compilation included; not a speed benchmark",
        "arms": [
            {
                "name": name,
                "method_config": method.as_dict(),
                "schedule": build_schedule(
                    method.method, steps=args.steps, n=method.n,
                    force_final_full=method.force_final_full,
                ).as_dict(),
            }
            for name, method in _arms(args)
        ],
    }


def _model_identity(
    snapshot: Path, *, repository: str | None, revision: str | None
) -> dict[str, Any]:
    """Fingerprint the local pipeline content without a private snapshot manifest.

    Hashing is outside inference timing and never copies weights into run output.
    Component-relative names keep the content identity portable across machines.
    """

    index = snapshot / "model_index.json"
    if not index.is_file():
        raise ValueError("model directory must contain model_index.json")
    files = [index]
    for component in _COMPONENTS:
        directory = snapshot / component
        if not directory.is_dir():
            raise ValueError(f"model component is missing: {component}")
        files.extend(path for path in directory.rglob("*") if path.is_file())
    inventory = [
        {
            "path": path.relative_to(snapshot).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(files)
    ]
    return {
        "repository": repository,
        "resolved_revision": revision,
        "content_sha256": digest_json(inventory),
        "files": inventory,
    }


def _load_pipeline(
    args: argparse.Namespace, runtime: Any, torch: Any
) -> tuple[Any, dict[str, Any]]:
    """Resolve an immutable snapshot and load the installed Diffusers pipeline."""

    from diffusers import FluxPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; generation requires the pinned GPU runtime")
    if args.device != "cuda":
        torch.cuda.set_device(args.device)
    runtime_identity = runtime.assert_runtime_identity()
    source = Path(args.model).expanduser()
    if source.is_dir():
        snapshot = source.resolve()
        # A user-supplied revision is descriptive only for a local directory;
        # the authoritative local identity is its complete component hash list.
        identity = _model_identity(snapshot, repository=None, revision=None)
    else:
        if source.is_absolute() or args.model.startswith(("./", "../", "~")):
            raise FileNotFoundError(f"local model directory does not exist: {args.model}")
        from huggingface_hub import snapshot_download

        requested = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else "main")
        snapshot = Path(
            snapshot_download(
                repo_id=args.model,
                revision=requested,
                local_files_only=args.local_files_only,
                allow_patterns=["model_index.json", *[f"{name}/*" for name in _COMPONENTS]],
            )
        )
        if not re.fullmatch(r"[0-9a-f]{40}", snapshot.name):
            raise RuntimeError("could not establish the resolved Hugging Face snapshot commit")
        identity = _model_identity(snapshot, repository=args.model, revision=snapshot.name)
    pipeline = FluxPipeline.from_pretrained(
        str(snapshot),
        torch_dtype=getattr(torch, args.dtype),
        local_files_only=True,
    ).to(args.device)
    # Explicit evaluation mode also covers custom local snapshots; gradients are
    # disabled by run() around preparation, denoising, and decoding.
    for component in (
        pipeline.transformer,
        pipeline.vae,
        pipeline.text_encoder,
        pipeline.text_encoder_2,
    ):
        component.eval()
    return pipeline, {"model": identity, "runtime": runtime_identity}


def _runtime_api() -> tuple[Any, Any]:
    """Keep heavyweight imports out of help, parsing, and dry-run paths."""

    import torch

    from . import diffusers_runtime

    return diffusers_runtime, torch


def _write_checksums(output: Path) -> None:
    """Seal completed run files with paths relative to the run directory."""

    lines = [
        f"{sha256_file(path)}  {path.relative_to(output).as_posix()}"
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one new run; failures leave a failed receipt and never complete it."""

    plan = build_plan(args)
    if args.dry_run:
        return plan
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    write_json(output / "manifest.json", plan)
    write_json(output / "summary.json", {"status": "running", "completed_arms": 0})
    records: list[dict[str, Any]] = []
    try:
        runtime, torch = _runtime_api()
        pipeline, identity = _load_pipeline(args, runtime, torch)
        plan["model"].update(identity["model"])
        plan["runtime"] = identity["runtime"]
        write_json(output / "manifest.json", plan)
        with torch.inference_mode():
            prepared = runtime.prepare_generation(
                pipeline,
                prompt=args.prompt,
                seed=args.seed,
                num_steps=args.steps,
                height=args.height,
                width=args.width,
                guidance_scale=args.guidance,
                max_sequence_length=args.max_sequence_length,
            )
            initial_hash = runtime.tensor_sha256(prepared.latent)
            if initial_hash != prepared.initial_latent_sha256:
                raise RuntimeError("prepared latent identity does not match its recorded hash")
            scheduler_template = copy.deepcopy(pipeline.scheduler)
            for (name, method), arm_plan in zip(_arms(args), plan["arms"], strict=True):
                print(f"zcache: running {name}", file=sys.stderr, flush=True)
                # The core clones its input latent. We additionally give each
                # arm isolated argument containers and a fresh scheduler copy.
                pipeline.scheduler = copy.deepcopy(scheduler_template)
                arm_prepared = replace(
                    prepared,
                    latent=prepared.latent.clone(),
                    model_kwargs=copy.deepcopy(prepared.model_kwargs),
                )
                torch.cuda.synchronize()
                start = time.perf_counter()
                latent, result = runtime.run_prepared(pipeline, arm_prepared, method)
                torch.cuda.synchronize()
                inference_seconds = time.perf_counter() - start
                final_hash = runtime.tensor_sha256(latent)
                if not bool(torch.isfinite(latent).all().item()):
                    raise RuntimeError(f"non-finite final latent in {name}")
                if runtime.tensor_sha256(prepared.latent) != initial_hash:
                    raise RuntimeError(f"shared initial latent was mutated by {name}")
                primary = dict(result.primary_counts)
                expected = arm_plan["schedule"]["counts"]
                if any(primary.get(action, 0) != count for action, count in expected.items()):
                    raise RuntimeError(f"actual primary counts differ from schedule in {name}")
                # Derive required windows independently of the backend receipt:
                # a disabled reflection path must not pass by returning zero
                # windows and a self-consistent, primary-only scheduler count.
                anchors = [
                    decision["step"]
                    for decision in arm_plan["schedule"]["decisions"]
                    if decision["action"] == "FULL"
                ]
                expected_windows = (
                    tuple((a, b) for a, b in zip(anchors, anchors[1:], strict=False) if b - a > 1)
                    if method.z_enabled
                    else ()
                )
                if tuple(result.reflected_windows) != expected_windows:
                    raise RuntimeError(f"actual reflection windows differ from schedule in {name}")
                replay_steps = sum(right - left for left, right in result.reflected_windows)
                if result.scheduler_calls != args.steps + replay_steps:
                    raise RuntimeError(f"scheduler/replay counts differ in {name}")
                if not method.z_enabled and replay_steps:
                    raise RuntimeError(f"unexpected reflection in {name}")
                torch.cuda.synchronize()
                start = time.perf_counter()
                image = runtime.decode_latent(
                    pipeline, latent, height=args.height, width=args.width
                )
                torch.cuda.synchronize()
                decode_seconds = time.perf_counter() - start
                if image.size != (args.width, args.height):
                    raise RuntimeError(f"decoded image dimensions differ in {name}")
                image_path = output / "images" / f"{name}.png"
                image.save(image_path, format="PNG")
                record = {
                    "name": name,
                    "method_config": method.as_dict(),
                    "schedule": arm_plan["schedule"],
                    "initial_latent_sha256": initial_hash,
                    "final_latent_sha256": final_hash,
                    "counts": {
                        "primary": primary,
                        "replay_steps": replay_steps,
                        "scheduler_calls": result.scheduler_calls,
                        "hooks": dict(result.hook_counts),
                    },
                    "reflected_windows": result.reflected_windows,
                    "inference_seconds": inference_seconds,
                    "decode_seconds": decode_seconds,
                    "image": image_path.relative_to(output).as_posix(),
                    "output_sha256": sha256_file(image_path),
                }
                records.append(record)
                with (output / "samples.jsonl").open("ab") as handle:
                    handle.write(canonical_json_bytes(record) + b"\n")
                # Release per-arm tensor references before the next arm so peak
                # residency does not grow with the length of the comparison.
                del latent, result, arm_prepared
        summary = {
            "status": "complete",
            "completed_at": datetime.now(UTC).isoformat(),
            "completed_arms": len(records),
            "initial_latent_sha256": initial_hash,
            "model_content_sha256": plan["model"]["content_sha256"],
            "timing_scope": plan["timing_scope"],
            "records": records,
        }
        write_json(output / "summary.json", summary)
        _write_checksums(output)
        return summary
    except BaseException as error:
        write_json(
            output / "summary.json",
            {
                "status": "failed",
                "completed_arms": len(records),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def main(argv: list[str] | None = None) -> int:
    """Console entry point with a nonzero exit status for generation failures."""

    args = parse_args(argv)
    try:
        result = run(args)
    except Exception as error:
        print(f"zcache: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0
