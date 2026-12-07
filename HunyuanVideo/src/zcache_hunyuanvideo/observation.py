# SPDX-License-Identifier: MIT
"""Observe completed backend calls without replacing sampling mathematics."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from typing import Any, Iterator


class ExecutionRecorder:
    """Count actual calls, including a partially executed failing generation."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.events: list[dict[str, Any]] = []

    def as_dict(self) -> dict[str, Any]:
        return {"counts": dict(self.counts), "prediction_events": list(self.events)}

    @contextmanager
    def attach(self, pipeline: Any) -> Iterator[None]:
        """Restore every instance override and hook even when inference fails."""

        original_predict = pipeline._predict_latents
        had_predict = "_predict_latents" in vars(pipeline)
        prior_predict = vars(pipeline).get("_predict_latents")
        observed_schedulers = []

        def before_forward(_module: Any, _args: Any, kwargs: Any) -> None:
            cache = kwargs.get("cache_dict")
            if not isinstance(cache, dict) or cache.get("type") not in {"full", "taylor"}:
                raise RuntimeError("transformer call has no recognized legacy cache state")
            self.counts["transformer_started"] += 1
            self.counts[f"transformer_{cache['type']}_started"] += 1

        def after_forward(_module: Any, _args: Any, kwargs: Any, _output: Any) -> None:
            self.counts["transformer_completed"] += 1
            self.counts[f"transformer_{kwargs['cache_dict']['type']}_completed"] += 1

        def observe_current_scheduler() -> None:
            # Native sampler.predict creates a fresh scheduler after entering
            # this context. Bind the object used by each actual prediction,
            # rather than an obsolete scheduler held before sampler.predict.
            scheduler = pipeline.scheduler
            if any(item[0] is scheduler for item in observed_schedulers):
                return
            original_step = scheduler.step
            observed_schedulers.append((scheduler, "step" in vars(scheduler), vars(scheduler).get("step")))

            def step(*args: Any, **kwargs: Any) -> Any:
                self.counts["scheduler_started"] += 1
                result = original_step(*args, **kwargs)
                self.counts["scheduler_completed"] += 1
                return result

            scheduler.step = step

        def predict(*args: Any, **kwargs: Any) -> Any:
            cache = kwargs.get("cache_dict")
            if not isinstance(cache, dict):
                raise RuntimeError("prediction call has no legacy cache state")
            event = {
                "call_index": len(self.events),
                "legacy_step_index": int(cache["step"]),
                "cache_type": str(cache["type"]),
                "merge_features": bool(cache["merge_features"]),
                "update_merged_features": bool(cache["update_merged_features"]),
                "fusion_weight": str(cache["fusion_weight"]),
                # Scalar weights are meaningful only on actual merged calls.
                "future_weight": float(cache["weight"]) if cache["merge_features"] else None,
                "status": "started",
            }
            self.events.append(event)
            self.counts["prediction_started"] += 1
            observe_current_scheduler()
            result = original_predict(*args, **kwargs)
            event["status"] = "completed"
            self.counts["prediction_completed"] += 1
            return result

        handles = []
        try:
            handles.append(pipeline.transformer.register_forward_pre_hook(before_forward, with_kwargs=True))
            handles.append(pipeline.transformer.register_forward_hook(after_forward, with_kwargs=True))
            pipeline._predict_latents = predict
            yield
        finally:
            if had_predict:
                pipeline._predict_latents = prior_predict
            else:
                vars(pipeline).pop("_predict_latents", None)
            for scheduler, had_step, prior_step in reversed(observed_schedulers):
                if had_step:
                    scheduler.step = prior_step
                else:
                    vars(scheduler).pop("step", None)
            for handle in reversed(handles):
                handle.remove()

    def validate_completed(self) -> None:
        """Require observed forward, scheduler, and prediction completion parity."""

        count = self.counts["prediction_completed"]
        keys = ("prediction_started", "transformer_started", "transformer_completed",
                "scheduler_started", "scheduler_completed")
        if count <= 0 or any(self.counts[key] != count for key in keys):
            raise RuntimeError("observed backend calls are incomplete or inconsistent")
        if any(event["status"] != "completed" for event in self.events):
            raise RuntimeError("a prediction event did not complete")
