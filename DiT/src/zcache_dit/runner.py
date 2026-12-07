"""Model loading and paired inference, isolated from dependency-free CLI planning."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .config import resolve_schedule
from .flops import block_flops_per_image
from .receipts import ExecutionTracker, file_sha256, write_json
from .vendor.april_schedule import april_zcache_sample_loop


def tensor_sha256(tensor: Any) -> str:
    """Bind tensor shape, dtype, and exact bytes, including bfloat16 tensors."""
    import hashlib
    import torch

    value = tensor.detach().cpu().contiguous()
    header = f"{value.dtype}|{tuple(value.shape)}|".encode()
    return hashlib.sha256(header + value.view(torch.uint8).numpy().tobytes()).hexdigest()


def _resolve_vae(source: str, revision: str) -> tuple[Path, dict]:
    """Resolve only the VAE config and selected weight file, then hash both."""
    path = Path(source).expanduser()
    if path.is_dir():
        resolved_revision = None
        origin = "local-directory"
    else:
        if path.is_absolute() or source.startswith(("./", "../", "~")):
            raise FileNotFoundError(f"local VAE directory does not exist: {source}")
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        config_path = Path(hf_hub_download(source, "config.json", revision=revision))
        path = config_path.parent
        # A fixed commit is used for the second request even if the requested
        # revision was a mutable ref. Both files must come from one snapshot.
        resolved_revision = path.name
        try:
            hf_hub_download(source, "diffusion_pytorch_model.safetensors", revision=resolved_revision)
        except EntryNotFoundError:
            hf_hub_download(source, "diffusion_pytorch_model.bin", revision=resolved_revision)
        origin = source
    config = path / "config.json"
    weights = path / "diffusion_pytorch_model.safetensors"
    if not weights.is_file():
        weights = path / "diffusion_pytorch_model.bin"
    if not config.is_file() or not weights.is_file():
        raise FileNotFoundError("VAE must contain config.json and a single safetensors or .bin weight file")
    return path, {
        "source": origin,
        "requested_revision": revision if origin != "local-directory" else None,
        "resolved_revision": resolved_revision,
        "files": {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size}
                  for p in (config, weights)},
        "use_safetensors": weights.suffix == ".safetensors",
    }


def _runtime(torch: Any, device: Any, compile_helpers: bool) -> dict:
    """Report the actual environment; candidate dependency pins are not evidence."""
    packages = {}
    for name in ("torch", "torchvision", "diffusers", "timm", "numpy", "Pillow", "accelerate"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "device": str(device),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "compile_taylor_helpers": compile_helpers,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        result["gpu"] = {"name": properties.name, "total_memory_bytes": properties.total_memory,
                         "compute_capability": [properties.major, properties.minor]}
        try:
            result["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
                text=True, timeout=10,
            ).strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            result["nvidia_smi"] = None
    return result


def _install_observers(diffusion: Any, tracker: ExecutionTracker) -> None:
    """Wrap model-evaluation boundaries, preserving the original return values."""
    for name, kind in (("ddim_sample", "ddim"), ("p_sample", "probe")):
        original = getattr(diffusion, name)

        def observed(*args: Any, _original: Any = original, _kind: str = kind, **kwargs: Any) -> Any:
            result = _original(*args, **kwargs)
            timestep = int(args[2][0].item())
            tracker.record(_kind, timestep, kwargs.get("cache_dict"))
            return result

        setattr(diffusion, name, observed)


def _source_hashes() -> dict[str, str]:
    """Bind the exact installed Python implementation without machine paths."""
    root = Path(__file__).parent
    return {str(path.relative_to(root)): file_sha256(path) for path in sorted(root.rglob("*.py"))}


def run(plan: dict) -> dict:
    """Generate one method or three paired methods using a single initial noise."""
    plan = resolve_schedule(plan)
    checkpoint = Path(plan["checkpoint"]).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DiT checkpoint does not exist: {checkpoint}")
    output = Path(plan["output"]).expanduser()
    # Claim the run before downloads or GPU allocation; failures retain a
    # concrete config and receipt instead of overwriting a prior attempt.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", plan)
    try:
        import numpy as np
        import torch
        from diffusers import AutoencoderKL
        from PIL import Image

        if plan["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use a supported GPU environment")
        device = torch.device(plan["device"])
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_grad_enabled(False)
        # Compile wrappers are preserved by default. Eager is an explicit,
        # recorded execution choice that changes no sampler decisions.
        if not plan["compile_taylor_helpers"]:
            import torch._dynamo
            torch._dynamo.config.disable = True
        from .vendor.diffusion import create_diffusion
        from .vendor.models import DiT_models

        model_identity = {"checkpoint_name": checkpoint.name,
                          "checkpoint_sha256": file_sha256(checkpoint),
                          "checkpoint_bytes": checkpoint.stat().st_size}
        vae_path, vae_identity = _resolve_vae(plan["vae"], plan["vae_revision"])
        model_identity["vae"] = vae_identity
        write_json(output / "model.json", model_identity)
        latent_size = plan["image_size"] // 8
        model = DiT_models["DiT-XL/2"](input_size=latent_size, num_classes=1000)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(state, dict) and "ema" in state:
            state = state["ema"]
        model.load_state_dict(state, strict=True)
        del state
        model = model.to(device).eval()
        vae = AutoencoderKL.from_pretrained(
            str(vae_path), local_files_only=True, use_safetensors=vae_identity["use_safetensors"],
        ).to(device).eval()
        runtime = _runtime(torch, device, plan["compile_taylor_helpers"])
        write_json(output / "runtime.json", runtime)
        write_json(output / "source.json", _source_hashes())

        generator = torch.Generator(device=device).manual_seed(plan["seed"])
        count = len(plan["classes"])
        base_noise = torch.randn(count, 4, latent_size, latent_size, device=device, generator=generator)
        noise = torch.cat([base_noise, base_noise], dim=0)
        labels = torch.tensor(plan["classes"] + [1000] * count, device=device)
        initial_hash = tensor_sha256(noise)
        records = []
        for method in plan["methods"]:
            method_output = output / method
            method_output.mkdir()
            diffusion = create_diffusion(str(plan["steps"]))
            tracker = ExecutionTracker()
            _install_observers(diffusion, tracker)
            # p_sample's future-anchor probe consumes RNG even though its
            # returned sample is discarded. Reset RNG per arm for pairing.
            torch.manual_seed(plan["seed"])
            latent = noise.clone()
            model_kwargs = {"y": labels.clone(), "cfg_scale": plan["cfg_scale"]}
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            april_z = method == "zcache" and plan["zcache_schedule"] == "april-2025"
            settings = plan.get("taylorseer_settings", plan) if method == "taylorseer" else plan
            started = time.perf_counter()
            common = dict(noise=latent, clip_denoised=False, model_kwargs=model_kwargs,
                          progress=False, device=device)
            with torch.inference_mode():
                if method == "full":
                    result = diffusion.ddim_sample_loop(model.forward_with_cfg, latent.shape, **common)
                elif april_z:
                    result = april_zcache_sample_loop(
                        diffusion, model.forward_with_cfg, latent.shape, forecast_steps=plan["n"],
                        force_final_full=plan["force_final_full"], **common,
                    )
                else:
                    result = diffusion.zigzag_taylor_ddim_sample_loop(
                        model.forward_with_cfg, latent.shape,
                        forecast_steps=plan["n"], invert_steps=0, merge_weight=1.0,
                        max_order=settings["max_order"], num_steps_before_cache=settings["warmup_steps"],
                        fusion_fn=plan["fusion_weight"] if method == "zcache" else None,
                        pure_taylor=method == "taylorseer",
                        force_final_full=plan["force_final_full"], **common,
                    )
                result = result[:count]
                decoded = vae.decode(result / 0.18215).sample
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            if not torch.isfinite(result).all() or not torch.isfinite(decoded).all():
                raise RuntimeError(f"nonfinite latent or image from {method}")
            pixels = torch.clamp(127.5 * decoded + 128.0, 0, 255).permute(0, 2, 3, 1)
            pixels = pixels.to("cpu", dtype=torch.uint8).numpy()
            images = []
            for index, (label, pixels_one) in enumerate(zip(plan["classes"], pixels, strict=True)):
                name = f"{index:03d}-class-{label:04d}.png"
                image_path = method_output / name
                Image.fromarray(np.asarray(pixels_one)).save(image_path)
                images.append({"class_id": label, "file": f"{method}/{name}",
                               "sha256": file_sha256(image_path)})
            record = {
                "method": method,
                "zcache_schedule": plan["zcache_schedule"] if method == "zcache" else None,
                "max_order": settings["max_order"] if method != "full" else None,
                "warmup_steps": settings["warmup_steps"] if method != "full" else None,
                "fusion_weight": plan["fusion_weight"] if method == "zcache" else None,
                "force_final_full": plan["force_final_full"] if method != "full" else None,
                "initial_latent_sha256": initial_hash,
                "final_latent_sha256": tensor_sha256(result),
                "counts": tracker.summary(),
                "elapsed_generation_and_decode_seconds": elapsed,
                "timing_scope": "instrumented generation plus VAE decode; includes first-use compilation; not clean latency",
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "images": images,
            }
            if april_z:
                # Derive cost from completed model calls, independently of the dry-run estimate.
                counts = record["counts"]
                record["block_flops_per_image"] = block_flops_per_image(
                    plan["image_size"], counts["full_calls"], counts["predict_calls"],
                )
            write_json(method_output / "events.json", tracker.events)
            write_json(method_output / "record.json", record)
            records.append(record)
        summary = {"schema_version": 1, "status": "complete", "methods": records,
                   "fusion_weight": plan["fusion_weight"], "zcache_schedule": plan["zcache_schedule"],
                   "force_final_full": plan["force_final_full"],
                   "shared_initial_latent_sha256": initial_hash,
                   "comparison": "same checkpoint, VAE, class IDs, CFG and initial noise; historical samplers retain their endpoint differences"}
        write_json(output / "summary.json", summary)
        return summary
    except Exception as error:
        write_json(output / "FAILED.json", {"status": "failed", "error_type": type(error).__name__,
                                            "message": str(error)})
        raise
