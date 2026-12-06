import math

import pytest
from catan_eval.pilot import INDEPENDENT_PAIR_VARIANCE, pairs_required, sample_sizes


def test_pairs_required_matches_normal_approximation():
    # (1.95996 + 0.84162)^2 * 0.125 / 0.1^2 = 98.1
    assert pairs_required(math.sqrt(INDEPENDENT_PAIR_VARIANCE), 0.10) == 99


def test_pairs_required_scales_inverse_square_in_effect():
    assert pairs_required(0.3, 0.05) > 3.5 * pairs_required(0.3, 0.10)


def test_sample_sizes_decrease_with_effect():
    sizes = sample_sizes(0.3)
    assert sizes["0.55"] > sizes["0.60"] > sizes["0.65"]


def test_pairs_required_rejects_bad_inputs():
    with pytest.raises(ValueError):
        pairs_required(0.3, 0)
