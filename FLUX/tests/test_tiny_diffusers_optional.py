"""Runs on the A100 runtime extra; local CPU-only development may skip it."""

import pytest


def test_tiny_diffusers_native_full_matches_hook_disabled_full() -> None:
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    from zcache_flux.diffusers_runtime import tensor_sha256
    from zcache_flux.hooks import FluxRootResidualHookBank, FluxTaylorHookBank
    from zcache_flux.types import Action

    torch.manual_seed(0)
    model = diffusers.FluxTransformer2DModel(
        patch_size=1,
        in_channels=4,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=8,
        num_attention_heads=1,
        joint_attention_dim=8,
        pooled_projection_dim=8,
        axes_dims_rope=(2, 2, 4),
    ).eval()
    hidden = torch.randn(1, 4, 4)
    kwargs = {
        "hidden_states": hidden,
        "encoder_hidden_states": torch.randn(1, 2, 8),
        "pooled_projections": torch.randn(1, 8),
        "timestep": torch.tensor([0.5]),
        "img_ids": torch.zeros(4, 3),
        "txt_ids": torch.zeros(2, 3),
        "return_dict": False,
    }
    with torch.no_grad():
        native = model(**kwargs)[0]
    root_bank = FluxRootResidualHookBank(model)
    with (
        torch.no_grad(),
        root_bank.transaction(
            Action.FULL,
            0,
            bypass_blocks=False,
            capture_residual=True,
        ) as root_full,
    ):
        root_hooked_full = model(**kwargs)[0]
    assert torch.max(torch.abs(native - root_hooked_full)).item() == 0.0
    with (
        torch.no_grad(),
        root_bank.transaction(
            Action.REUSE,
            1,
            bypass_blocks=True,
            capture_residual=False,
            injected_residual=root_full.staged_residual,
        ),
    ):
        root_reused = model(**kwargs)[0]
    assert torch.max(torch.abs(native - root_reused)).item() == 0.0
    assert root_bank.execution_counts["double_block_bypass"] == 1
    assert root_bank.execution_counts["single_block_bypass"] == 1
    root_bank.remove()

    bank = FluxTaylorHookBank(model, strict_95_sites=False)
    with torch.no_grad(), bank.transaction(Action.FULL, 0):
        hooked_full = model(**kwargs)[0]
    assert torch.max(torch.abs(native - hooked_full)).item() == 0.0
    assert bank.execution_counts["feature_original_forward"] == len(bank.feature_sites)

    # A predicted step must execute the outer FLUX blocks while bypassing every
    # selected feature module through Diffusers' public hook API.
    with torch.no_grad(), bank.transaction(Action.PREDICT, 1):
        model(**kwargs)
    assert bank.execution_counts["feature_bypass"] == len(bank.feature_sites)
    assert bank.execution_counts["transaction_PREDICT"] == 1

    bank.remove()
    with torch.no_grad():
        hook_disabled = model(**kwargs)[0]
    assert torch.max(torch.abs(native - hook_disabled)).item() == 0.0

    bfloat = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    assert tensor_sha256(bfloat) == tensor_sha256(bfloat.clone())
