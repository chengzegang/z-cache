# Research adaptation: the Taylor prediction helpers trace through the Z-Cache
# DiT and FLUX implementations. See THIRD_PARTY_NOTICES.md for the upstream terms.
from typing import Dict, Tuple
import torch
import math


@torch.compile
def derivative_approximation(
    module_cache: Dict[int, torch.Tensor],
    feature: torch.Tensor,
    step: int,
    last_activated_step: int,
    max_order: int,
) -> Dict[int, torch.Tensor]:
    """
    Compute derivative approximation.
    :param cache_dic: Cache dictionary.
    :param current: Current step information.
    """

    updated_taylor_factors: Dict[int, torch.Tensor] = {}
    updated_taylor_factors[0] = feature

    if last_activated_step > 0:
        difference_distance = step - last_activated_step
        for i in range(min(max_order, len(module_cache))):
            updated_taylor_factors[i + 1] = (updated_taylor_factors[i] - module_cache[i]) / difference_distance

    return updated_taylor_factors


def taylor_formula(module_cache: Dict[int, torch.Tensor], step: int, last_activated_step: int) -> torch.Tensor:
    """
    Compute Taylor expansion error.
    :param cache_dic: Cache dictionary.
    :param current: Current step information.
    """
    x = step - last_activated_step

    output = torch.zeros_like(module_cache[0])

    for i in range(len(module_cache)):
        output += (1 / math.factorial(i)) * module_cache[i] * (x**i)

    return output


def update_module_cache(cache_dict: dict, output: torch.Tensor):
    module_cache = cache_dict["cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]]
    if "last_cache" in cache_dict:
        cache_dict["last_cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]] = module_cache
    new_module_cache = derivative_approximation(module_cache, output, cache_dict["step"], cache_dict["last_activated_step"], cache_dict["max_order"])
    cache_dict["cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]] = new_module_cache


def _compute_values(x: torch.Tensor, gate: torch.Tensor, module_cache: Dict[int, torch.Tensor], step: int, last_activated_step: int) -> torch.Tensor:
    values = taylor_formula(module_cache, step, last_activated_step)
    return x + gate * values


_compiled_compute_values = torch.compile(_compute_values)


def compute_values(x: torch.Tensor, gate: torch.Tensor, cache_dict: Dict) -> torch.Tensor:
    module_cache = cache_dict["cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]]
    if cache_dict["test_FLOPs"]:
        return _compute_values(x, gate, module_cache, cache_dict["step"], cache_dict["last_activated_step"])
    else:
        return _compiled_compute_values(x, gate, module_cache, cache_dict["step"], cache_dict["last_activated_step"])


def _merge_values(
    x: torch.Tensor,
    gate: torch.Tensor,
    module_cache: Dict[int, torch.Tensor],
    future_module_cache: Dict[int, torch.Tensor],
    step: int,
    last_activated_step: int,
    second_last_activated_step: int,
    weight: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Merge values from two caches.
    :param cache_dic: Cache dictionary.
    :param current: Current step information.
    """
    values = taylor_formula(module_cache, step, second_last_activated_step)
    future_values = taylor_formula(future_module_cache, step, last_activated_step)
    merged_values = values * (1 - weight) + future_values * weight
    return x + gate * merged_values, merged_values


_compiled_merge_values = torch.compile(_merge_values)


def merge_values(x: torch.Tensor, gate: torch.Tensor, cache_dict: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    module_cache = cache_dict["last_cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]]
    future_module_cache = cache_dict["cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]]
    if cache_dict["test_FLOPs"]:
        return _merge_values(
            x,
            gate,
            module_cache,
            future_module_cache,
            cache_dict["step"],
            cache_dict["last_activated_step"],
            cache_dict["second_last_activated_step"],
            cache_dict["weight"],
        )
    else:
        return _compiled_merge_values(
            x,
            gate,
            module_cache,
            future_module_cache,
            cache_dict["step"],
            cache_dict["last_activated_step"],
            cache_dict["second_last_activated_step"],
            cache_dict["weight"],
        )


def update_merged_values(cache_dict: Dict, merged_values: torch.Tensor):
    last_module_cache = cache_dict["last_cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]]
    new_module_cache = derivative_approximation(last_module_cache, merged_values, cache_dict["step"], cache_dict["second_last_activated_step"], cache_dict["max_order"])
    cache_dict["cache"][cache_dict["stream"]][cache_dict["layer"]][cache_dict["module"]] = new_module_cache
