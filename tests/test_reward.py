import math
from types import SimpleNamespace

import numpy as np
import pytest

from mr_align import Advantage, Space, fit_soft_em


def space(start, row):
    matrix = np.array([[0, *start, 0], [0, *row, 0], [0, .4, .6, 0], [0, 0, 0, 1.]])
    return SimpleNamespace(
        state_to_index={"start": 0, "framing": 1, "explanation": 2, "stop": 3},
        _normalize_state_name=Space._normalize_state_name,
        transfer_matrix_with_em=matrix,
        transfer_matrix=np.eye(4),
    )


def make_advantage(**kwargs):
    return Advantage(space((.2, .8), (.1, .9)), space((.4, .6), (.8, .2)),
                     space((.05, .95), (.2, .8)), **kwargs)


def test_pooled_reference_and_set_probabilities():
    adv = make_advantage()
    assert adv.transition_weight(["start"], ["framing"], True) == pytest.approx(2)
    both = ["framing", "Explanation"]
    # The ratio of sums is 1. Averaging two separately clipped ratios differs.
    assert adv.transition_weight(["framing"], both, True) == pytest.approx(1)
    assert adv.transition_weight(both, ["explination"], True) == pytest.approx(.8 / 1.5)
    assert adv.transition_weight(both[::-1], both, False) == pytest.approx(1)
    assert adv.transition_weight(["framing"], ["framing"], True) == pytest.approx(math.e)
    assert adv.transition_weight(["start"], ["framing"], False) == pytest.approx(1 / math.e)


def test_weighted_thoughts_and_unweighted_answer():
    adv = make_advantage()
    steps = [["framing"], ["framing", "explanation"]]
    reward = adv.segment_reward([4, 5, 8], [1, 1, 3], steps, True)
    assert reward == pytest.approx(2 * 3 + 4 + 5)
    assert adv.segment_reward([7], [4], [], False) == 3
    assert make_advantage(log=True).segment_reward([7], [4], [], True) == 3


@pytest.mark.parametrize("steps", [[], [[]], [["unknown"]], [["stop"]], [["a", "a"]]])
def test_bad_annotations_fail(steps):
    with pytest.raises(ValueError):
        make_advantage().segment_reward([1, 2], [0, 0], steps, True)


def test_algorithm_2_mask_smoothing_and_soft_counts():
    mask = np.array([[0, 1, 1], [0, 1, 1], [0, 0, 1]], dtype=bool)
    p, posterior, counts = fit_soft_em(
        [([0], [1, 2]), ([1], [2])], 3, mask, max_iter=1, damping=.6
    )
    np.testing.assert_allclose(counts, [[0, .5, .5], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_allclose(posterior, counts + .1 * mask)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p[2, 2] == 1 and p[1, 1] == pytest.approx(.4 * .5 + .6 * .1 / 1.2)
