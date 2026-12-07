"""FLUX-only cache experiment helpers.

The package intentionally exposes a small explicit surface. Experiment scripts
import concrete functions; there is no plugin registry.
"""

from .schedules import build_schedule
from .types import Action, MethodConfig, ScheduleTrace

__all__ = ["Action", "MethodConfig", "ScheduleTrace", "build_schedule"]
