"""Typed contracts shared by the FLUX experiment scripts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .taylor import validate_fusion_weight


class Action(StrEnum):
    """The only three primary-path actions used by this experiment."""

    FULL = "FULL"
    REUSE = "REUSE"
    PREDICT = "PREDICT"


SUPPORTED_METHODS = frozenset(
    {"full", "taylorseer", "speca_o2", "magcache", "teacache", "sencache", "d2cache"}
)


@dataclass(frozen=True, slots=True)
class MethodConfig:
    """A concrete method configuration with no dynamic import surface."""

    method: str
    n: int
    z_enabled: bool = False
    max_order: int = 1
    fusion_weight: str = "linear"
    reflection_backend: str = "taylorseer_block"
    endpoint_diagnostic: str = "off"
    endpoint_site_diagnostics: bool = False
    parameters: dict[str, Any] | None = None
    force_final_full: bool = False

    def __post_init__(self) -> None:
        validate_fusion_weight(self.fusion_weight)
        if not isinstance(self.force_final_full, bool):
            raise ValueError("force_final_full must be a boolean")
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(f"unsupported FLUX experiment method: {self.method}")
        if self.n <= 0:
            raise ValueError("n must be positive")
        if self.max_order not in {1, 2}:
            raise ValueError("only Taylor orders 1 and 2 are supported")
        if self.reflection_backend not in {"taylorseer_block", "root_residual_linear"}:
            raise ValueError("unsupported FLUX reflection backend")
        if self.endpoint_diagnostic not in {"off", "observe", "refresh"}:
            raise ValueError("endpoint_diagnostic must be off, observe, or refresh")
        if not isinstance(self.endpoint_site_diagnostics, bool):
            raise ValueError("endpoint_site_diagnostics must be a boolean")
        if self.endpoint_site_diagnostics and self.endpoint_diagnostic not in {
            "observe",
            "refresh",
        }:
            raise ValueError("endpoint site diagnostics require observe or refresh mode")
        if self.endpoint_diagnostic in {"observe", "refresh"} and not (
            self.method == "taylorseer"
            and self.n in {6, 8}
            and self.z_enabled
            and self.max_order == 1
            and self.fusion_weight == "linear"
            and self.reflection_backend == "taylorseer_block"
        ):
            raise ValueError(
                "endpoint diagnostics are restricted to canonical TaylorSeer+Z "
                "at equivalent N in {6, 8}"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n": self.n,
            "z_enabled": self.z_enabled,
            "max_order": self.max_order,
            "fusion_weight": self.fusion_weight,
            "reflection_backend": self.reflection_backend,
            "endpoint_diagnostic": self.endpoint_diagnostic,
            "endpoint_site_diagnostics": self.endpoint_site_diagnostics,
            "parameters": self.parameters or {},
            "force_final_full": self.force_final_full,
        }


@dataclass(frozen=True, slots=True)
class StepDecision:
    """One frozen primary-path scheduling decision."""

    step: int
    action: Action
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"step": self.step, "action": self.action.value, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class ScheduleTrace:
    """Replayable schedule shared by a Base/+Z pair."""

    method: str
    decisions: tuple[StepDecision, ...]

    def __post_init__(self) -> None:
        expected = list(range(len(self.decisions)))
        actual = [decision.step for decision in self.decisions]
        if actual != expected:
            raise ValueError(f"schedule steps must be contiguous: {actual}")
        if not self.decisions or self.decisions[0].action is not Action.FULL:
            raise ValueError("every schedule must start with FULL")

    @property
    def digest(self) -> str:
        payload = {
            "method": self.method,
            "decisions": [decision.as_dict() for decision in self.decisions],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def counts(self) -> dict[str, int]:
        return {
            action.value: sum(decision.action is action for decision in self.decisions)
            for action in Action
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "digest": self.digest,
            "counts": self.counts,
            "decisions": [decision.as_dict() for decision in self.decisions],
        }
