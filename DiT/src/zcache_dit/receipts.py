"""Small, dependency-free hashing and execution accounting helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    """Stream model-sized files without duplicating them in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Publish only a new receipt; refuse to overwrite previous evidence."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


class ExecutionTracker:
    """Observe calls around the frozen sampler without modifying its decisions.

    Future-anchor ``p_sample`` probes are primary network calls, but not DDIM
    trajectory updates. Replay includes the closed-window endpoint update.
    """

    def __init__(self) -> None:
        self.events: list[dict] = []

    def record(self, kind: str, timestep: int, cache: dict | None) -> None:
        """Record a completed model call with its actual cache execution mode."""
        replay = bool(cache and cache.get("merge_features", False))
        mode = "full" if cache is None else cache.get("type", "ddim")
        self.events.append({"kind": kind, "step": timestep,
                            "execution": "full" if mode in {"full", "ddim"} else "predict",
                            "replay": replay,
                            "endpoint_update": bool(cache and cache.get("update_merged_features", False))})

    def summary(self) -> dict[str, int]:
        """Separate expensive FULL evaluations from prediction and replay calls."""
        return {
            "total_model_calls": len(self.events),
            "full_calls": sum(e["execution"] == "full" for e in self.events),
            "predict_calls": sum(e["execution"] == "predict" for e in self.events),
            "primary_calls": sum(not e["replay"] for e in self.events),
            "primary_ddim_calls": sum(not e["replay"] and e["kind"] == "ddim" for e in self.events),
            "future_anchor_probe_calls": sum(e["kind"] == "probe" for e in self.events),
            "replay_calls": sum(e["replay"] for e in self.events),
            "replay_endpoint_updates": sum(e["endpoint_update"] for e in self.events),
        }
