import pytest
from rewardlab.stats import mean_std, confidence_interval, repeated_regret


def test_mean_std():
    m, s = mean_std([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert m == pytest.approx(5.0)
    assert s == pytest.approx(2.0)


def test_mean_std_empty():
    with pytest.raises(ValueError):
        mean_std([])


def test_confidence_interval_contains_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    lo, hi = confidence_interval(values, z=1.0)
    assert lo < 3.0 < hi
    assert lo < hi


def test_repeated_regret():
    samples = repeated_regret([0.0, 1.0], steps=100, runs=5)
    assert len(samples) == 5
    assert all(x >= 0 for x in samples)
    with pytest.raises(ValueError):
        repeated_regret([0.0, 1.0], steps=10, runs=0)
