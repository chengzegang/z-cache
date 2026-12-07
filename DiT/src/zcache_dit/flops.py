"""Per-image estimates using the DiT research implementation's block FLOP counter."""

from collections import Counter

from .vendor.april_schedule import april_schedule


def block_flops_per_image(image_size: int, full_calls: int, predict_calls: int) -> int:
    """Count all XL/2 blocks for one image's conditional and unconditional CFG passes."""
    if image_size not in (256, 512):
        raise ValueError("DiT-XL/2 supports image sizes 256 and 512")
    if full_calls < 0 or predict_calls < 0:
        raise ValueError("Model call counts must be nonnegative")

    batch, width, heads, depth = 2, 1152, 16, 28
    # The VAE downsamples by 8 and XL/2 uses 2 x 2 latent patches.
    tokens = (image_size // 16) ** 2
    mlp_width = 4 * width

    # vendor/attention.py charges two FLOPs per multiply-add in QKV, QK,
    # attention-value and output projections, plus query scaling and softmax.
    qkv = 2 * batch * tokens * width * (3 * width)
    scale = batch * tokens * width
    attention_products = 4 * batch * tokens**2 * width
    softmax = 5 * batch * heads * tokens**2
    output_projection = 2 * batch * tokens * width**2
    attention = qkv + scale + attention_products + softmax + output_projection

    # vendor/models.py counts both norms, both MLP projections and GELU on
    # full calls. Its only counted work on predictions and merges is AdaLN's
    # SiLU plus its linear projection, counted at one FLOP per weight.
    norms = 2 * batch * tokens * width
    mlp = 4 * batch * tokens * width * mlp_width + 6 * batch * tokens * mlp_width
    adaln = batch * width + batch * width * (6 * width)
    full_block = attention + norms + mlp + adaln
    return depth * (full_calls * full_block + predict_calls * adaln)


def april_estimate(steps: int, n: int, image_size: int, force_final_full: bool) -> dict:
    """Estimate block FLOPs from the same action sequence used for sampling."""
    actions = Counter(action for _, action in april_schedule(steps, n, force_final_full))
    full = actions["full"] + actions["probe"]
    predictions, replays = actions["predict"], actions["merge"]
    total = block_flops_per_image(image_size, full, predictions + replays)
    reference = block_flops_per_image(image_size, steps, 0)
    return {
        "full_calls": full,
        "primary_predict_calls": predictions,
        "replay_calls": replays,
        "block_flops_per_image": total,
        "flops_speedup_over_full": reference / total,
    }
