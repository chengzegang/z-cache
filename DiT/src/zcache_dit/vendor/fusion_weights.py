"""Principled, parameter-free fusion weights for bidirectional Taylor caches.

The returned value is always the weight of the *future* Taylor prediction:

    fused = (1 - weight) * past_prediction + weight * future_prediction

All policies use the same normalized position inside an anchor interval. This
matches the discrete step coordinate in which the repository estimates and
evaluates its Taylor coefficients.
"""

from __future__ import annotations

from collections.abc import Callable
from math import comb


NEW_FUSION_FUNCTIONS = (
    "remainder-ratio",
    "variance-optimal",
    "jet-smoothstep",
)

# The NeurIPS submission's original Z-Cache fusion rule (Eq. 10).  Keep this
# arm explicitly named so fresh comparisons never depend on a legacy
# model-specific fallback selected by ``fusion_fn=None``.
ORIGINAL_ZCACHE_FUSION_FUNCTION = "linear"

FUSION_FUNCTIONS = (
    ORIGINAL_ZCACHE_FUSION_FUNCTION,
    *NEW_FUSION_FUNCTIONS,
)


def normalized_segment_position(current_span: float, total_span: float) -> float:
    """Return the current position in an anchor interval, clipped to ``[0, 1]``.

    Args:
        current_span: Distance from the past anchor in Taylor-step coordinates.
        total_span: Distance between the past and future anchors.

    Raises:
        ValueError: If a distance is non-finite, negative, or the interval is
            degenerate.
    """

    current = float(current_span)
    total = float(total_span)
    if current < 0.0 or total <= 0.0:
        raise ValueError(
            "Fusion spans must satisfy current_span >= 0 and total_span > 0; "
            f"received current_span={current_span!r}, total_span={total_span!r}."
        )

    position = current / total
    if position != position or position in (float("inf"), float("-inf")):
        raise ValueError(
            "Fusion spans must be finite; "
            f"received current_span={current_span!r}, total_span={total_span!r}."
        )
    return min(max(position, 0.0), 1.0)


def _symmetric_power_ratio(position: float, exponent: int) -> float:
    """Normalize two symmetric power-law confidence terms."""

    if position <= 0.0:
        return 0.0
    if position >= 1.0:
        return 1.0
    past_error_scale = position**exponent
    future_error_scale = (1.0 - position) ** exponent
    return past_error_scale / (past_error_scale + future_error_scale)


def _generalized_smoothstep(position: float, order: int) -> float:
    """Evaluate the order-``order`` generalized smoothstep polynomial.

    This is the regularized beta polynomial ``I_x(order + 1, order + 1)``.
    Its first ``order`` derivatives vanish at both endpoints, so the transition
    preserves the local Taylor jets supplied by each anchor.
    """

    if position <= 0.0:
        return 0.0
    if position >= 1.0:
        return 1.0

    # Closed-form polynomial avoids a SciPy dependency in generation jobs.
    polynomial = 0.0
    for k in range(order + 1):
        coefficient = comb(order + k, k) * comb(2 * order + 1, order - k)
        polynomial += coefficient * ((-position) ** k)
    return (position ** (order + 1)) * polynomial


def fusion_weight(
    name: str,
    current_span: float,
    total_span: float,
    taylor_order: int,
) -> float:
    """Compute the future-anchor weight for an explicit Z-Cache policy.

    ``linear`` is the frozen original Z-Cache rule from Eq. (10):
    ``weight = current_span / total_span``.  It uses the same reflection path
    as every other policy; only the convex fusion weight changes.

    ``remainder-ratio`` assigns inverse-confidence weights under a local Taylor
    remainder magnitude proportional to distance**(order + 1).

    ``variance-optimal`` is the minimum-variance convex weight when the two
    Taylor remainders are locally unbiased, independent, and have variances
    proportional to distance**(2 * (order + 1)).

    ``jet-smoothstep`` is the unique symmetric generalized smoothstep of the
    selected order, with matching endpoint values and zero derivatives through
    that order at both anchors.
    """

    if name not in FUSION_FUNCTIONS:
        choices = ", ".join(FUSION_FUNCTIONS)
        raise ValueError(f"Unknown fusion function {name!r}; expected one of: {choices}.")
    if isinstance(taylor_order, bool) or not isinstance(taylor_order, int) or taylor_order < 0:
        raise ValueError(f"taylor_order must be a non-negative integer; received {taylor_order!r}.")

    position = normalized_segment_position(current_span, total_span)
    if name == ORIGINAL_ZCACHE_FUSION_FUNCTION:
        return position

    remainder_order = taylor_order + 1

    if name == "remainder-ratio":
        return _symmetric_power_ratio(position, remainder_order)
    if name == "variance-optimal":
        return _symmetric_power_ratio(position, 2 * remainder_order)
    return _generalized_smoothstep(position, taylor_order)


def make_fusion_weight_fn(name: str, taylor_order: int) -> Callable[[float, float], float]:
    """Bind a policy name and Taylor order to the legacy two-span call shape."""

    # Validate once before a generation loop starts.
    fusion_weight(name, 0.0, 1.0, taylor_order)

    def weight_fn(current_span: float, total_span: float) -> float:
        return fusion_weight(name, current_span, total_span, taylor_order)

    return weight_fn
