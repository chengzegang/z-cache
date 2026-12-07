"""Resolve the Z-Cache schedule for CLI requests and saved inference plans."""

from .flops import april_estimate
from .vendor.april_schedule import APRIL_COMMIT, APRIL_MAX_ORDER, APRIL_PAST_WEIGHT
from .vendor.fusion_weights import make_fusion_weight_fn


ZCACHE_SCHEDULES = ("standard", "april-2025")
APRIL_FUSION = f"fixed-past-{APRIL_PAST_WEIGHT}"


def resolve_schedule(plan: dict) -> dict:
    """Return effective settings before model loading, including for pre-0.2.2 plans."""
    schedule = plan.get("zcache_schedule", "standard")
    if schedule not in ZCACHE_SCHEDULES:
        raise ValueError(f"Unknown Z-Cache schedule: {schedule}")
    plan = {"force_final_full": False, "warmup_steps": 1, **plan, "zcache_schedule": schedule}
    policy = plan.get("fusion_weight")
    if schedule == "april-2025" and "zcache" in plan["methods"]:
        if policy not in (None, APRIL_FUSION):
            raise ValueError("april-2025 uses a fixed past weight of 0.33; omit --fusion-weight "
                             "or use --zcache-schedule standard")
        plan.update(fusion_weight=APRIL_FUSION, max_order=APRIL_MAX_ORDER, warmup_steps=0,
                    invert_steps=0, schedule_commit=APRIL_COMMIT)
        if "taylorseer" in plan["methods"]:
            # An opt-in Z arm in a paired comparison must not change the baseline.
            plan["taylorseer_settings"] = {"max_order": 1, "warmup_steps": 1}
        plan["schedule_estimate"] = april_estimate(plan["steps"], plan["n"], plan["image_size"],
                                                  plan["force_final_full"])
    else:
        plan["fusion_weight"] = "linear" if policy is None else policy
        make_fusion_weight_fn(plan["fusion_weight"], plan["max_order"])
    return plan
