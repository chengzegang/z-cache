import numpy as np
import pytest

from zcache_flux.taylor import TaylorHistory, d2_signed_recurrence, future_weight


def test_order_two_matches_recovered_finite_difference_formula() -> None:
    history = TaylorHistory(max_order=2)
    for step in (0, 2, 5, 8):
        history.commit(history.stage(step, np.array([step * step + 2 * step + 3.0])))
    # At step 8 the recovered cache holds f0=83, f1=15, f2=2 and evaluates
    # f0 + f1*x + f2*x^2/2 around that latest FULL anchor.
    assert history.predict(11) == pytest.approx([137.0])


def test_logical_step_zero_anchor_still_builds_first_derivative() -> None:
    history = TaylorHistory(max_order=1)
    history.commit(history.stage(0, np.array([1.0])))
    history.commit(history.stage(2, np.array([5.0])))
    assert history.factors[1] == pytest.approx([2.0])


@pytest.mark.parametrize(
    "mode",
    ["linear", "remainder-ratio", "variance-optimal", "jet-smoothstep"],
)
def test_all_fusion_weights_have_exact_endpoints(mode: str) -> None:
    assert future_weight(mode, step=2, left=2, right=8) == 0.0
    assert future_weight(mode, step=8, left=2, right=8) == 1.0


def test_d2_signed_recurrence_keeps_delta_sign() -> None:
    result = d2_signed_recurrence(np.array([10.0]), np.array([-3.0]), np.array([1.0]))
    assert result == pytest.approx([8.0])
