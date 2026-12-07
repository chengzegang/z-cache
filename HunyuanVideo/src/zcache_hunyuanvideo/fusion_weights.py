# SPDX-License-Identifier: MIT
"""Standard-library future-anchor weights for the native 13B sampler.

These policies use the same definitions as the public DiT backend. This module
is self-contained so installing HunyuanVideo does not import another model.
The caller blends ``past * (1 - weight) + future * weight`` in Taylor-step
coordinates, including when native denoising indices run backwards.
"""

from __future__ import annotations

from collections.abc import Callable
from math import comb, isfinite

FUSION_FUNCTIONS = ("linear", "remainder-ratio", "variance-optimal", "jet-smoothstep")


def fusion_weight(name: str, current_span: float, total_span: float, taylor_order: int) -> float:
    """Return the future weight; unsupported policies never select a fallback.

The remainder rule normalizes distance to the power ``order + 1``; the variance
rule doubles that exponent. The jet rule is the generalized smoothstep of the
Taylor order, with endpoint derivatives vanishing through that order. These
are local modeling assumptions, not a claim of universal optimality.
"""
    if name not in FUSION_FUNCTIONS:
        raise ValueError(f"Unknown fusion policy {name!r}; expected one of: {', '.join(FUSION_FUNCTIONS)}")
    if isinstance(taylor_order, bool) or not isinstance(taylor_order, int) or taylor_order < 0:
        raise ValueError("taylor_order must be a nonnegative integer")
    current, total = float(current_span), float(total_span)
    if not isfinite(current) or not isfinite(total) or current < 0 or total <= 0:
        raise ValueError("fusion spans must be finite, with current_span >= 0 and total_span > 0")
    # Clip beyond-anchor positions exactly as in the DiT policy definition.
    position = min(current / total, 1.0)
    if position == 0.0 or position == 1.0 or name == "linear":
        return position
    if name in {"remainder-ratio", "variance-optimal"}:
        exponent = (taylor_order + 1) * (2 if name == "variance-optimal" else 1)
        past_error = position**exponent
        future_error = (1.0 - position)**exponent
        return past_error / (past_error + future_error)
    # I_x(order + 1, order + 1), written as a finite polynomial to avoid SciPy.
    polynomial = sum(comb(taylor_order + k, k) * comb(2 * taylor_order + 1, taylor_order - k)
                     * (-position)**k for k in range(taylor_order + 1))
    return position**(taylor_order + 1) * polynomial


def make_fusion_weight_fn(name: str, taylor_order: int) -> Callable[[float, float], float]:
    """Bind immutable per-call settings before any denoising or cache mutation."""
    fusion_weight(name, 0.0, 1.0, taylor_order)

    def weight_fn(current_span: float, total_span: float) -> float:
        return fusion_weight(name, current_span, total_span, taylor_order)

    return weight_fn
