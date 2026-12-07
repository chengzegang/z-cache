import pytest

from zcache_dit.flops import april_estimate, block_flops_per_image


@pytest.mark.parametrize("image_size,full", [(256, 474_705_624_064), (512, 2_103_945_001_984)])
def test_block_counter_matches_vendor_branches(image_size, full):
    # Independent totals from the 28 source blocks for one dual-CFG image.
    assert block_flops_per_image(image_size, 1, 0) == full
    assert block_flops_per_image(image_size, 0, 1) == 445_971_456


def test_april_n7_estimate_matches_reconstructed_trace():
    estimate = april_estimate(50, 7, 256, False)
    assert estimate == {
        "full_calls": 8,
        "primary_predict_calls": 41,
        "replay_calls": 5,
        "block_flops_per_image": 3_818_159_679_488,
        "flops_speedup_over_full": pytest.approx(6.21641921649),
    }
    forced = april_estimate(50, 7, 256, True)
    assert forced["full_calls"] == 9
    assert forced["block_flops_per_image"] == 3_818_159_679_488 + 474_705_624_064


def test_estimate_uses_selected_grid_and_resolution_for_full_reference():
    estimate = april_estimate(33, 7, 512, False)
    full_reference = 33 * 2_103_945_001_984
    assert estimate["flops_speedup_over_full"] == full_reference / estimate["block_flops_per_image"]
