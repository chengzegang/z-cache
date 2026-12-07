# Modified by the Z-Cache contributors from the Apache-2.0 Diffusers 0.39
# FluxPipeline workflow. Preparation and decoding are separate from the sampling
# loop so that Z-Cache can replay closed windows through installed pipeline helpers.
# See THIRD_PARTY_NOTICES.md for the upstream source and license.
# Copyright 2025 Black Forest Labs and The HuggingFace Team. All rights reserved.
"""Pinned Diffusers 0.39 FLUX preparation, execution, and decoding."""

from __future__ import annotations

import copy
import hashlib
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from importlib import metadata
from typing import Any

from .hooks import FluxRootResidualHookBank, FluxTaylorHookBank, require_pinned_diffusers
from .runtime import (
    FluxExperimentLoop,
    LoopResult,
    PrimaryResidualPath,
    TrajectoryEventCallback,
)
from .schedules import build_schedule
from .taylor import validate_fusion_weight
from .types import Action, MethodConfig, ScheduleTrace

PINNED_PACKAGES = {
    "torch": "2.11.0",
    "diffusers": "0.39.0",
    "transformers": "5.6.0",
    "accelerate": "1.13.0",
    "numpy": "1.26.4",
}


class RuntimeIdentityError(RuntimeError):
    """Raised before generation when the pinned GPU identity drifts."""


@dataclass(frozen=True, slots=True)
class PreparedFlux:
    latent: Any
    timesteps: tuple[Any, ...]
    model_kwargs: dict[str, Any]
    initial_latent_sha256: str


def _installed_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError as error:
        raise RuntimeIdentityError(f"required package is missing: {distribution}") from error


def assert_runtime_identity() -> dict[str, Any]:
    """Require the exact versions approved for the A100 parity stage."""

    observed = {name: _installed_version(name) for name in PINNED_PACKAGES}
    mismatches = {
        name: {"expected": expected, "observed": observed[name]}
        for name, expected in PINNED_PACKAGES.items()
        if not (
            observed[name] == expected
            or (name == "torch" and observed[name] == f"{expected}+cu129")
        )
    }
    if mismatches:
        raise RuntimeIdentityError(f"runtime version mismatch: {mismatches}")
    import torch

    if torch.version.cuda != "12.9":
        raise RuntimeIdentityError(f"expected CUDA 12.9 wheel, found {torch.version.cuda!r}")
    require_pinned_diffusers()
    return {
        "packages": observed,
        "torch_cuda": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def tensor_sha256(tensor: Any) -> str:
    """Hash exact dtype, shape, and CPU bytes for a prepared latent."""

    import torch

    contiguous = tensor.detach().to("cpu").contiguous()
    header = f"{contiguous.dtype}|{tuple(contiguous.shape)}|".encode()
    raw_bytes = contiguous.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(header + raw_bytes).hexdigest()


def prepare_generation(
    pipeline: Any,
    *,
    prompt: str,
    seed: int,
    num_steps: int,
    height: int,
    width: int,
    guidance_scale: float,
    max_sequence_length: int,
) -> PreparedFlux:
    """Use only installed FluxPipeline helpers to prepare one exact sample."""

    assert_runtime_identity()
    import torch
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps

    device = getattr(pipeline, "_execution_device", None) or getattr(pipeline, "device", None)
    if device is None:
        raise RuntimeIdentityError("FluxPipeline exposes no execution device")
    device = torch.device(device)
    pipeline.check_inputs(
        prompt,
        None,
        height,
        width,
        prompt_embeds=None,
        pooled_prompt_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=max_sequence_length,
    )
    prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        device=device,
        num_images_per_prompt=1,
        prompt_embeds=None,
        pooled_prompt_embeds=None,
        max_sequence_length=max_sequence_length,
        lora_scale=None,
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    channels = int(pipeline.transformer.config.in_channels) // 4
    latent, image_ids = pipeline.prepare_latents(
        1,
        channels,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        None,
    )
    sigmas = torch.linspace(1.0, 1.0 / num_steps, num_steps, dtype=torch.float64).tolist()
    scheduler_config = pipeline.scheduler.config

    def config_value(name: str, default: Any) -> Any:
        if isinstance(scheduler_config, dict):
            return scheduler_config.get(name, default)
        return getattr(scheduler_config, name, default)

    if bool(config_value("use_flow_sigmas", False)):
        sigmas = None
    mu = calculate_shift(
        int(latent.shape[1]),
        int(config_value("base_image_seq_len", 256)),
        int(config_value("max_image_seq_len", 4096)),
        float(config_value("base_shift", 0.5)),
        float(config_value("max_shift", 1.15)),
    )
    timesteps, _ = retrieve_timesteps(
        pipeline.scheduler,
        num_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    pipeline.scheduler.set_begin_index(0)
    guidance = None
    if bool(pipeline.transformer.config.guidance_embeds):
        guidance = torch.full(
            (latent.shape[0],),
            guidance_scale,
            device=device,
            dtype=torch.float32,
        )
    return PreparedFlux(
        latent=latent,
        timesteps=tuple(timesteps),
        model_kwargs={
            "encoder_hidden_states": prompt_embeds,
            "guidance": guidance,
            "img_ids": image_ids,
            "joint_attention_kwargs": {},
            "pooled_projections": pooled_prompt_embeds,
            "txt_ids": text_ids,
        },
        initial_latent_sha256=tensor_sha256(latent),
    )


def run_prepared(
    pipeline: Any,
    prepared: PreparedFlux,
    method: MethodConfig,
    *,
    calibration_signals: list[float] | None = None,
    expected_policy_trace: list[float | None] | None = None,
    schedule_override: ScheduleTrace | None = None,
    flops_recorder: Callable[[Any, dict[str, Any]], float] | None = None,
    trajectory_callback: TrajectoryEventCallback | None = None,
) -> tuple[Any, LoopResult]:
    """Run the explicit FLUX loop without copying the upstream model/pipeline."""

    # Keep invalid direct calls from installing hooks before configuration fails.
    validate_fusion_weight(method.fusion_weight)
    schedule = schedule_override or build_schedule(
        method.method,
        steps=len(prepared.timesteps),
        n=method.n,
        signals=calibration_signals,
        parameters=method.parameters,
        force_final_full=method.force_final_full,
    )
    if schedule.method != method.method or len(schedule.decisions) != len(prepared.timesteps):
        raise ValueError("frozen schedule does not match the prepared method/step count")
    if method.force_final_full and schedule.decisions[-1].action is not Action.FULL:
        # A caller-supplied trace is identified by its digest and must be replayed exactly.
        action = schedule.decisions[-1].action.value
        raise ValueError(f"frozen schedule ends in {action} and conflicts with force_final_full")
    primary = PrimaryResidualPath(method=method.method)

    def rng_state_getter() -> tuple[Any, Any]:
        """Snapshot only the CPU and active CUDA generator states."""

        import torch

        return (
            torch.get_rng_state().clone(),
            torch.cuda.get_rng_state(device=prepared.latent.device).clone(),
        )

    def rng_state_setter(state: tuple[Any, Any]) -> None:
        import torch

        cpu_state, cuda_state = state
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(cuda_state, device=prepared.latent.device)

    def rng_state_digest(state: tuple[Any, Any]) -> str:
        digest = hashlib.sha256()
        for value in state:
            contiguous = value.detach().to("cpu").contiguous()
            digest.update(contiguous.numpy().tobytes())
        return digest.hexdigest()

    def transformer_call(latent: Any, step: int) -> Any:
        # Reuse the scheduler-provided value without routing through
        # ``new_tensor(tensor)``, which emits a copy-construction warning.
        timestep = prepared.timesteps[step].to(
            device=latent.device,
            dtype=latent.dtype,
        )
        timestep = timestep.expand(latent.shape[0]).to(dtype=latent.dtype) / 1000
        transformer_kwargs = {
            "hidden_states": latent,
            "timestep": timestep,
            "return_dict": False,
            **prepared.model_kwargs,
        }
        if flops_recorder is not None:
            def snapshot_transaction() -> tuple[Any, Any, Any]:
                taylor_session = hook_bank.session if hook_bank is not None else None
                root_session = (
                    root_hook_bank.session if root_hook_bank is not None else None
                )
                taylor_snapshot = None
                if taylor_session is not None:
                    taylor_snapshot = (
                        taylor_session,
                        dict(taylor_session.staged),
                        dict(taylor_session.observed),
                        Counter(taylor_session.counters),
                    )
                root_snapshot = None
                if root_session is not None:
                    root_snapshot = (
                        root_session,
                        {
                            "root_hidden_states": root_session.root_hidden_states,
                            "temb": root_session.temb,
                            "policy_modulated_input": root_session.policy_modulated_input,
                            "policy_relative_l1": root_session.policy_relative_l1,
                            "mapped_score": root_session.mapped_score,
                            "staged_residual": root_session.staged_residual,
                            "counters": Counter(root_session.counters),
                        },
                    )
                primary_snapshot = (
                    primary.previous,
                    primary.older,
                    primary.interval_score,
                    primary.accumulated_score,
                    dict(primary.counts),
                )
                return taylor_snapshot, root_snapshot, primary_snapshot

            def restore_transaction(snapshot: tuple[Any, Any, Any]) -> None:
                taylor_snapshot, root_snapshot, primary_snapshot = snapshot
                if taylor_snapshot is not None:
                    session, staged, observed, counters = taylor_snapshot
                    session.staged = staged
                    session.observed = observed
                    session.counters = counters
                if root_snapshot is not None:
                    session, fields = root_snapshot
                    for field, value in fields.items():
                        setattr(session, field, value)
                (
                    primary.previous,
                    primary.older,
                    primary.interval_score,
                    primary.accumulated_score,
                    primary.counts,
                ) = primary_snapshot

            # Compile cached Taylor math once without calflops' temporary
            # module hooks. This forward is transaction-isolated and excluded
            # from the measurement, matching the historical warm boundary.
            if (
                hook_bank is not None
                and hook_bank.session is not None
                and hook_bank.needs_flops_compile_warmup()
            ):
                warmup_snapshot = snapshot_transaction()
                try:
                    pipeline.transformer(**transformer_kwargs)
                finally:
                    restore_transaction(warmup_snapshot)
            diagnostic_snapshot = snapshot_transaction()
            try:
                flops_recorder(pipeline.transformer, transformer_kwargs)
            finally:
                restore_transaction(diagnostic_snapshot)
        result = pipeline.transformer(
            **transformer_kwargs,
        )
        return result[0]

    def scheduler_step(noise_pred: Any, step: int, latent: Any) -> Any:
        # Each call receives an isolated copy positioned at the exact step.
        # This prevents reflection replay from advancing the primary scheduler.
        scheduler = copy.deepcopy(pipeline.scheduler)
        scheduler.set_begin_index(step)
        result = scheduler.step(
            noise_pred,
            prepared.timesteps[step],
            latent,
            return_dict=False,
        )[0]
        return result.to(latent.dtype) if result.dtype != latent.dtype else result

    # Hooks can wrap the same module. Register each cleanup immediately so
    # setup errors and sampling failures both unwind in reverse installation order.
    with ExitStack() as cleanup:
        hook_bank = None
        if method.method in {"taylorseer", "speca_o2"} or (
            method.z_enabled and method.reflection_backend == "taylorseer_block"
        ):
            hook_bank = FluxTaylorHookBank(pipeline.transformer, max_order=method.max_order)
            cleanup.callback(hook_bank.remove)

        root_hook_bank = None
        if method.method in {"magcache", "teacache", "sencache", "d2cache"} or (
            method.z_enabled and method.reflection_backend == "root_residual_linear"
        ):
            root_hook_bank = FluxRootResidualHookBank(
                pipeline.transformer,
                method=method.method,
                parameters=method.parameters,
            )
            cleanup.callback(root_hook_bank.remove)

        loop = FluxExperimentLoop(
            schedule=schedule,
            transformer_call=transformer_call,
            scheduler_step=scheduler_step,
            primary=primary,
            hook_bank=hook_bank,
            root_hook_bank=root_hook_bank,
            z_enabled=method.z_enabled,
            fusion_weight=method.fusion_weight,
            max_order=method.max_order,
            reflection_backend=method.reflection_backend,
            expected_policy_trace=expected_policy_trace,
            d2_denominator_epsilon=float((method.parameters or {}).get("denominator_epsilon", 1e-8)),
            endpoint_diagnostic=method.endpoint_diagnostic,
            endpoint_site_diagnostics=method.endpoint_site_diagnostics,
            rng_state_getter=(
                rng_state_getter
                if method.endpoint_diagnostic in {"observe", "refresh"}
                else None
            ),
            rng_state_setter=(
                rng_state_setter
                if method.endpoint_diagnostic in {"observe", "refresh"}
                else None
            ),
            rng_state_digest=(
                rng_state_digest
                if method.endpoint_diagnostic in {"observe", "refresh"}
                else None
            ),
            trajectory_callback=trajectory_callback,
        )
        result = loop.run(prepared.latent)
    return result.latent, result


def decode_latent(pipeline: Any, latent: Any, *, height: int, width: int) -> Any:
    """Decode through the pinned installed VAE and image processor."""

    unpacked = pipeline._unpack_latents(latent, height, width, pipeline.vae_scale_factor)
    unpacked = (unpacked / pipeline.vae.config.scaling_factor) + pipeline.vae.config.shift_factor
    decoded = pipeline.vae.decode(unpacked, return_dict=False)[0]
    images = pipeline.image_processor.postprocess(decoded, output_type="pil")
    if len(images) != 1:
        raise RuntimeIdentityError(f"expected one decoded image, found {len(images)}")
    return images[0]
