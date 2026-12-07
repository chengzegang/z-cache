from typing import Dict
import torch
import math


@torch.compile
def derivative_approximation(
    module_cache: Dict,
    feature: torch.Tensor,
    step: int,
    last_activated_step: int,
    max_order: int,
):
    """
    Compute derivative approximation.
    :param cache_dic: Cache dictionary.
    :param current: Current step information.
    """
    updated_taylor_factors = {}
    updated_taylor_factors[0] = feature

    if last_activated_step > 0:
        difference_distance = step - last_activated_step
        for i in range(min(max_order, len(module_cache))):
            updated_taylor_factors[i + 1] = (updated_taylor_factors[i] - module_cache[i]) / difference_distance

    return updated_taylor_factors


@torch.compile
def taylor_formula(module_cache: Dict, step: int, last_activated_step: int) -> torch.Tensor:
    """
    Compute Taylor expansion error.
    :param cache_dic: Cache dictionary.
    :param current: Current step information.
    """
    x = step - last_activated_step

    output = 0

    for i in range(len(module_cache)):
        output += (1 / math.factorial(i)) * module_cache[i] * (x**i)

    return output
