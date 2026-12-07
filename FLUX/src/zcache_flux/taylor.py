# Modified by the Z-Cache contributors. The research Taylor routines were
# adapted to per-site factor histories, tensor trees and closed-window fusion.
# The 2026-12-07 FLUX release distributes the combined program under GPLv3.
# See THIRD_PARTY_NOTICES.md for the DiT and FLUX sources.
"""TaylorSeer feature prediction and closed-window fusion for FLUX hooks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

Tree = Any


def _tree_map(function: Any, *trees: Tree) -> Tree:
    first = trees[0]
    if isinstance(first, dict):
        return {key: _tree_map(function, *(tree[key] for tree in trees)) for key in first}
    if isinstance(first, tuple):
        return tuple(
            _tree_map(function, *(tree[index] for tree in trees)) for index in range(len(first))
        )
    if isinstance(first, list):
        return [
            _tree_map(function, *(tree[index] for tree in trees)) for index in range(len(first))
        ]
    return function(*trees)


def clone_tree(tree: Tree) -> Tree:
    """Detach and clone tensors while also supporting NumPy test fixtures."""

    def clone_leaf(value: Any) -> Any:
        if hasattr(value, "detach"):
            return value.detach().clone()
        if hasattr(value, "copy"):
            return value.copy()
        return value

    return _tree_map(clone_leaf, tree)


def detach_tree(tree: Tree) -> Tree:
    """Detach tensors without a multi-GiB clone; copy mutable CPU fixtures."""

    def detach_leaf(value: Any) -> Any:
        if hasattr(value, "detach"):
            return value.detach()
        if hasattr(value, "copy"):
            return value.copy()
        return value

    return _tree_map(detach_leaf, tree)


def _add(left: Tree, right: Tree) -> Tree:
    return _tree_map(lambda a, b: a + b, left, right)


def _subtract(left: Tree, right: Tree) -> Tree:
    return _tree_map(lambda a, b: a - b, left, right)


def _scale(tree: Tree, factor: float) -> Tree:
    return _tree_map(lambda value: value * factor, tree)


def _divide(tree: Tree, divisor: int) -> Tree:
    return _tree_map(lambda value: value / divisor, tree)


@dataclass(slots=True)
class TaylorHistory:
    """Historical TaylorSeer derivative factors at the latest FULL anchor."""

    max_order: int = 2
    anchor_step: int | None = None
    factors: dict[int, Tree] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_order not in {1, 2}:
            raise ValueError("TaylorSeer migration only supports order 1 or 2")

    def stage(self, step: int, value: Tree) -> tuple[int, dict[int, Tree]]:
        """Stage the recovered finite-difference factors transactionally."""

        if self.anchor_step is not None and step <= self.anchor_step:
            raise ValueError("FULL anchor steps must increase")
        updated = {0: detach_tree(value)}
        # The historical pipeline uses descending internal indices, where the
        # first anchor is strictly positive. This clean runner uses ascending
        # logical indices, so the equivalent condition is simply that a
        # previous anchor exists.
        if self.anchor_step is not None:
            distance = step - self.anchor_step
            for order in range(min(self.max_order, len(self.factors))):
                updated[order + 1] = _divide(
                    _subtract(updated[order], self.factors[order]),
                    distance,
                )
        return step, updated

    def commit(self, pending: tuple[int, dict[int, Tree]]) -> None:
        """Commit only after the whole transformer/scheduler step succeeds."""

        self.anchor_step, self.factors = pending

    def predict(self, step: int) -> Tree:
        """Evaluate the recovered Taylor formula around the latest FULL step."""

        if self.anchor_step is None or not self.factors:
            raise RuntimeError("cannot predict before a FULL anchor")
        offset = step - self.anchor_step
        result = _tree_map(lambda value: value * 0, self.factors[0])
        for order in range(len(self.factors)):
            coefficient = 1 / math.factorial(order)
            result = _add(
                result,
                _scale(self.factors[order], coefficient * (offset**order)),
            )
        return result


FUSION_WEIGHTS = frozenset(
    {"linear", "remainder-ratio", "variance-optimal", "jet-smoothstep"}
)


def validate_fusion_weight(mode: str) -> None:
    """Reject unsupported policies before a run or hook transaction can mutate state."""

    if not isinstance(mode, str) or mode not in FUSION_WEIGHTS:
        raise ValueError(f"unsupported fusion weight: {mode}")


def future_weight(
    mode: str,
    *,
    step: int,
    left: int,
    right: int,
    order: int = 2,
) -> float:
    """Return the future-prediction weight with exact endpoint behavior."""

    validate_fusion_weight(mode)
    if not left <= step <= right or left == right:
        raise ValueError("fusion step must lie in a non-empty closed interval")
    ratio = (step - left) / (right - left)
    if mode == "linear":
        return ratio
    if mode == "jet-smoothstep":
        return ratio * ratio * (3.0 - 2.0 * ratio)
    exponent = order + 1 if mode == "remainder-ratio" else 2 * (order + 1)
    left_error = float(step - left) ** exponent
    right_error = float(right - step) ** exponent
    denominator = left_error + right_error
    return 0.0 if denominator == 0.0 else left_error / denominator


def fuse_closed_window(
    past_prediction: Tree,
    future_prediction: Tree,
    *,
    mode: str,
    step: int,
    left: int,
    right: int,
    order: int = 2,
) -> Tree:
    """Fuse past/future Taylor predictions without changing primary scheduling."""

    weight = future_weight(mode, step=step, left=left, right=right, order=order)
    return _add(_scale(past_prediction, 1.0 - weight), _scale(future_prediction, weight))


def d2_signed_recurrence(previous: Tree, delta_1: Tree, delta_2: Tree) -> Tree:
    """D2Cache's signed second-order recurrence on the primary residual path."""

    return _add(_add(previous, delta_1), delta_2)
