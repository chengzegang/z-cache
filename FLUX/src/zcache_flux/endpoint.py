"""Bounded scalar diagnostics for Forward-Again endpoint comparisons."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

SITE_METRICS_SCHEMA = "zcache_flux.endpoint_taylor_state_metrics.v2"
SITE_METRICS_COMPARISONS = (
    {
        "comparison": "provisional_full_vs_canonical_reconciled",
        "reference_state": "provisional_full",
        "candidate_state": "canonical_reconciled",
    },
    {
        "comparison": "provisional_full_vs_replay_conditioned_oracle",
        "reference_state": "provisional_full",
        "candidate_state": "replay_conditioned_oracle",
    },
    {
        "comparison": "canonical_reconciled_vs_replay_conditioned_oracle",
        "reference_state": "canonical_reconciled",
        "candidate_state": "replay_conditioned_oracle",
    },
)
SITE_METRIC_ORDERS = (0, 1)
SITE_METRIC_FIELDS = (
    "comparison",
    "reference_state",
    "candidate_state",
    "order",
    "site",
    "block_type",
    "block_index",
    "layer",
    "element_count",
    "relative_l1",
    "relative_l2",
    "cosine",
    "max_abs",
    "norm",
)


@dataclass(frozen=True, slots=True)
class DeferredTensorMetricTerms:
    """FP32 scalar reductions retained until one batched host transfer.

    Each field except ``element_count`` is a zero-dimensional Torch tensor or
    NumPy scalar. No reference or candidate feature tensor is retained here.
    """

    element_count: int
    reference_l1: Any
    reference_l2_squared: Any
    error_l1: Any
    error_l2_squared: Any
    dot: Any
    max_abs: Any
    candidate_l2_squared: Any
    backend: str


def _paired_leaves(
    reference: Any,
    candidate: Any,
    *,
    path: str = "root",
) -> Iterator[tuple[Any, Any]]:
    """Yield matching tensor/array leaves while rejecting structural drift."""

    if isinstance(reference, Mapping):
        if not isinstance(candidate, Mapping) or tuple(reference) != tuple(candidate):
            raise ValueError(f"endpoint tree structure differs at {path}")
        for key in reference:
            yield from _paired_leaves(
                reference[key],
                candidate[key],
                path=f"{path}.{key}",
            )
        return
    if isinstance(reference, tuple):
        if not isinstance(candidate, tuple) or len(reference) != len(candidate):
            raise ValueError(f"endpoint tree structure differs at {path}")
        for index, (left, right) in enumerate(zip(reference, candidate, strict=True)):
            yield from _paired_leaves(left, right, path=f"{path}[{index}]")
        return
    if isinstance(reference, list):
        if not isinstance(candidate, list) or len(reference) != len(candidate):
            raise ValueError(f"endpoint tree structure differs at {path}")
        for index, (left, right) in enumerate(zip(reference, candidate, strict=True)):
            yield from _paired_leaves(left, right, path=f"{path}[{index}]")
        return
    yield reference, candidate


def _leaf_statistics(
    reference: Any,
    candidate: Any,
) -> tuple[int, float, float, float, float, float, float, float]:
    """Return count, L1/L2 reference and error sums, dot product, and max error."""

    if hasattr(reference, "detach"):
        if not hasattr(candidate, "detach") or tuple(reference.shape) != tuple(candidate.shape):
            raise ValueError("endpoint tensor shapes differ")
        left = reference.detach().float()
        right = candidate.detach().float()
        difference = right - left
        return (
            int(left.numel()),
            float(left.abs().sum().item()),
            float(left.square().sum().item()),
            float(difference.abs().sum().item()),
            float(difference.square().sum().item()),
            float((left * right).sum().item()),
            float(difference.abs().max().item()) if left.numel() else 0.0,
            float(right.square().sum().item()),
        )

    # NumPy is a locked project dependency and supplies the dependency-light
    # CPU-test path without importing Torch.
    import numpy as np

    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(candidate, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("endpoint array shapes differ")
    difference = right - left
    return (
        int(left.size),
        float(np.abs(left).sum()),
        float(np.square(left).sum()),
        float(np.abs(difference).sum()),
        float(np.square(difference).sum()),
        float(np.multiply(left, right).sum()),
        float(np.abs(difference).max()) if left.size else 0.0,
        float(np.square(right).sum()),
    )


def _deferred_leaf_statistics(
    reference: Any,
    candidate: Any,
) -> DeferredTensorMetricTerms:
    """Reduce one matching leaf to FP32 device scalars without synchronizing."""

    if hasattr(reference, "detach"):
        if not hasattr(candidate, "detach") or tuple(reference.shape) != tuple(candidate.shape):
            raise ValueError("endpoint tensor shapes differ")
        left = reference.detach().float()
        right = candidate.detach().float()
        if left.device != right.device:
            raise ValueError("endpoint tensors must be on the same device")
        difference = right - left
        zero = left.new_zeros(())
        return DeferredTensorMetricTerms(
            element_count=int(left.numel()),
            reference_l1=left.abs().sum(),
            reference_l2_squared=left.square().sum(),
            error_l1=difference.abs().sum(),
            error_l2_squared=difference.square().sum(),
            dot=(left * right).sum(),
            max_abs=difference.abs().max() if left.numel() else zero,
            candidate_l2_squared=right.square().sum(),
            backend="torch",
        )

    import numpy as np

    left = np.asarray(reference, dtype=np.float32)
    right = np.asarray(candidate, dtype=np.float32)
    if left.shape != right.shape:
        raise ValueError("endpoint array shapes differ")
    difference = right - left
    return DeferredTensorMetricTerms(
        element_count=int(left.size),
        reference_l1=np.abs(left).sum(dtype=np.float32),
        reference_l2_squared=np.square(left).sum(dtype=np.float32),
        error_l1=np.abs(difference).sum(dtype=np.float32),
        error_l2_squared=np.square(difference).sum(dtype=np.float32),
        dot=np.multiply(left, right).sum(dtype=np.float32),
        max_abs=np.abs(difference).max() if left.size else np.float32(0.0),
        candidate_l2_squared=np.square(right).sum(dtype=np.float32),
        backend="numpy",
    )


def _combine_deferred_terms(
    left: DeferredTensorMetricTerms,
    right: DeferredTensorMetricTerms,
) -> DeferredTensorMetricTerms:
    """Combine leaf reductions while preserving a deferred device scalar path."""

    if left.backend != right.backend:
        raise ValueError("endpoint comparison mixes tensor and array leaves")
    if left.backend == "torch":
        import torch

        max_abs = torch.maximum(left.max_abs, right.max_abs)
    else:
        import numpy as np

        max_abs = np.maximum(left.max_abs, right.max_abs)
    return DeferredTensorMetricTerms(
        element_count=left.element_count + right.element_count,
        reference_l1=left.reference_l1 + right.reference_l1,
        reference_l2_squared=left.reference_l2_squared + right.reference_l2_squared,
        error_l1=left.error_l1 + right.error_l1,
        error_l2_squared=left.error_l2_squared + right.error_l2_squared,
        dot=left.dot + right.dot,
        max_abs=max_abs,
        candidate_l2_squared=left.candidate_l2_squared + right.candidate_l2_squared,
        backend=left.backend,
    )


def deferred_tensor_metric_terms(
    reference: Any,
    candidate: Any,
) -> DeferredTensorMetricTerms:
    """Reduce one feature tree to bounded FP32 scalars without host transfer."""

    combined: DeferredTensorMetricTerms | None = None
    for left, right in _paired_leaves(reference, candidate):
        leaf = _deferred_leaf_statistics(left, right)
        combined = leaf if combined is None else _combine_deferred_terms(combined, leaf)
    if combined is None or combined.element_count <= 0:
        raise ValueError("endpoint comparison has no elements")
    return combined


def finalize_site_metrics(
    terms_by_key: Mapping[tuple[str, int, str], DeferredTensorMetricTerms],
    *,
    expected_sites: tuple[str, ...],
    expected_count: int,
) -> tuple[dict[str, float | int | str], ...]:
    """Finalize the registered state/order/site grid with one host transfer."""

    canonical_sites = tuple(sorted(expected_sites))
    if (
        len(canonical_sites) != expected_count
        or len(set(canonical_sites)) != expected_count
        or any(not site for site in canonical_sites)
    ):
        raise ValueError(f"endpoint diagnostics require exactly {expected_count} unique sites")
    expected_keys = {
        (entry["comparison"], order, site)
        for entry in SITE_METRICS_COMPARISONS
        for order in SITE_METRIC_ORDERS
        for site in canonical_sites
    }
    if set(terms_by_key) != expected_keys:
        missing = sorted(expected_keys - set(terms_by_key))
        extra = sorted(set(terms_by_key) - expected_keys)
        raise ValueError(
            "endpoint site metric coverage differs; "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )

    ordered_keys = tuple(
        (entry["comparison"], order, site)
        for entry in SITE_METRICS_COMPARISONS
        for order in SITE_METRIC_ORDERS
        for site in canonical_sites
    )
    ordered = tuple(terms_by_key[key] for key in ordered_keys)
    backends = {terms.backend for terms in ordered}
    if len(backends) != 1:
        raise ValueError("endpoint site metrics mix tensor and array backends")
    if any(terms.element_count <= 0 for terms in ordered):
        raise ValueError("endpoint site metric has no elements")

    scalar_rows = [
        (
            terms.reference_l1,
            terms.reference_l2_squared,
            terms.error_l1,
            terms.error_l2_squared,
            terms.dot,
            terms.max_abs,
            terms.candidate_l2_squared,
        )
        for terms in ordered
    ]
    if ordered[0].backend == "torch":
        import torch

        # One stacked CPU transfer synchronizes the complete registered grid,
        # avoiding per-site/order/comparison ``.item()`` barriers on GPU.
        values = (
            torch.stack([torch.stack(row) for row in scalar_rows])
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .tolist()
        )
    else:
        import numpy as np

        values = np.asarray(scalar_rows, dtype=np.float32).tolist()

    epsilon = 1e-12
    rows: list[dict[str, float | int | str]] = []
    comparison_registry = {
        entry["comparison"]: entry for entry in SITE_METRICS_COMPARISONS
    }
    for key, terms, statistics in zip(ordered_keys, ordered, values, strict=True):
        comparison, order, site = key
        registry_entry = comparison_registry[comparison]
        parts = site.split(".")
        if len(parts) != 3 or parts[0] not in {
            "transformer_blocks",
            "single_transformer_blocks",
        }:
            raise ValueError(f"endpoint site identity is not canonical: {site!r}")
        try:
            block_index = int(parts[1])
        except ValueError as error:
            raise ValueError(f"endpoint site block index is invalid: {site!r}") from error
        block_type = "double" if parts[0] == "transformer_blocks" else "single"
        layer = parts[2]
        if block_type == "double":
            identity_valid = 0 <= block_index < 19 and layer in {
                "attn",
                "ff",
                "ff_context",
            }
        else:
            identity_valid = 0 <= block_index < 38 and layer == "proj_out"
        if not identity_valid:
            raise ValueError(f"endpoint site identity is not canonical: {site!r}")
        (
            reference_l1,
            reference_l2_squared,
            error_l1,
            error_l2_squared,
            dot,
            max_abs,
            candidate_l2_squared,
        ) = (float(value) for value in statistics)
        if min(reference_l2_squared, error_l2_squared, candidate_l2_squared) < 0:
            raise ValueError(f"endpoint site metric has a negative squared norm at {site!r}")
        reference_l2 = math.sqrt(reference_l2_squared)
        candidate_l2 = math.sqrt(candidate_l2_squared)
        denominator = reference_l2 * candidate_l2
        row: dict[str, float | int | str] = {
            "comparison": comparison,
            "reference_state": registry_entry["reference_state"],
            "candidate_state": registry_entry["candidate_state"],
            "order": order,
            "site": site,
            "block_type": block_type,
            "block_index": block_index,
            "layer": layer,
            "element_count": terms.element_count,
            "relative_l1": error_l1 / max(reference_l1, epsilon),
            "relative_l2": math.sqrt(error_l2_squared) / max(reference_l2, epsilon),
            "cosine": (
                dot / denominator
                if denominator > epsilon
                else float(reference_l2 == candidate_l2)
            ),
            "max_abs": max_abs,
            "norm": reference_l2,
        }
        if tuple(row) != SITE_METRIC_FIELDS:
            raise AssertionError("endpoint site metric field order drifted")
        if not all(
            math.isfinite(float(row[key]))
            for key in (
                "order",
                "block_index",
                "element_count",
                "relative_l1",
                "relative_l2",
                "cosine",
                "max_abs",
                "norm",
            )
        ):
            raise ValueError(f"endpoint site metric is non-finite at {site!r}")
        rows.append(row)
    return tuple(rows)


def relative_tensor_metrics(reference: Any, candidate: Any) -> dict[str, float | int]:
    """Compute global relative L1/L2, cosine, and max-absolute discrepancy.

    The reference is always the first argument. Tree leaves are reduced into
    one bounded JSON record, so no model tensors cross the artifact boundary.
    """

    element_count = 0
    reference_l1 = 0.0
    reference_l2_squared = 0.0
    error_l1 = 0.0
    error_l2_squared = 0.0
    dot = 0.0
    max_abs = 0.0
    candidate_l2_squared = 0.0
    for left, right in _paired_leaves(reference, candidate):
        (
            leaf_count,
            leaf_reference_l1,
            leaf_reference_l2_squared,
            leaf_error_l1,
            leaf_error_l2_squared,
            leaf_dot,
            leaf_max_abs,
            leaf_candidate_l2_squared,
        ) = _leaf_statistics(left, right)
        element_count += leaf_count
        reference_l1 += leaf_reference_l1
        reference_l2_squared += leaf_reference_l2_squared
        error_l1 += leaf_error_l1
        error_l2_squared += leaf_error_l2_squared
        dot += leaf_dot
        max_abs = max(max_abs, leaf_max_abs)
        candidate_l2_squared += leaf_candidate_l2_squared
    if element_count == 0:
        raise ValueError("endpoint comparison has no elements")

    epsilon = 1e-12
    reference_l2 = math.sqrt(reference_l2_squared)
    candidate_l2 = math.sqrt(candidate_l2_squared)
    denominator = reference_l2 * candidate_l2
    cosine = dot / denominator if denominator > epsilon else float(reference_l2 == candidate_l2)
    metrics: dict[str, float | int] = {
        "element_count": element_count,
        "relative_l1": error_l1 / max(reference_l1, epsilon),
        "relative_l2": math.sqrt(error_l2_squared) / max(reference_l2, epsilon),
        "cosine": cosine,
        "max_abs": max_abs,
    }
    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise ValueError("endpoint comparison produced a non-finite metric")
    return metrics
