import numpy as np

from arwl.stats import mean_ci, paired_p, wilson


def test_paired_p_detects_a_clear_gain():
    assert paired_p([0.5, 0.6, 0.55, 0.52, 0.58]) < 1e-4


def test_paired_p_does_not_reward_noise():
    rng = np.random.default_rng(0)
    ps = [paired_p(rng.standard_normal(8)) for _ in range(4000)]
    assert 0.035 < np.mean(np.array(ps) < 0.05) < 0.065        # calibrated: about 5% false positives


def test_paired_p_edge_cases():
    assert paired_p([0.1]) == 1.0
    assert paired_p([0.2, 0.2, 0.2]) == 0.0
    assert paired_p([-0.2, -0.2]) == 1.0


def test_mean_ci_and_wilson():
    m, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert lo < m == 2.0 < hi
    p, lo, hi = wilson(5, 100)
    assert lo < p == 0.05 < hi
