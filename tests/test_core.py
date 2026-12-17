import pytest
from rewardlab.core import BanditEnv, Strategy, run_simulation, render_text, render_json


def test_bandit_env_basics():
    env = BanditEnv([0.0, 1.0], seed=1)
    assert env.best == 1.0
    val = env.pull(1)
    assert isinstance(val, float)
    with pytest.raises(IndexError):
        env.pull(9)


def test_bandit_env_requires_arm():
    with pytest.raises(ValueError):
        BanditEnv([])


def test_strategy_warmup_and_update():
    s = Strategy(3, epsilon=0.0, c=2.0, seed=0)
    first = [s.select() for _ in range(3)]
    assert sorted(first) == [0, 1, 2]  # each untried arm pulled exactly once

    s.update(0, 1.0)
    assert s.counts[0] == 1 and s.values[0] == 1.0
    s.update(0, 3.0)
    assert s.values[0] == pytest.approx(2.0)


def test_strategy_rejects_bad_params():
    with pytest.raises(ValueError):
        Strategy(0)
    with pytest.raises(ValueError):
        Strategy(2, epsilon=1.5)


def test_run_simulation_ucb_finds_best_arm():
    res = run_simulation([0.0, 0.0, 2.0], steps=1500, strategy="ucb", seed=7)
    assert res.arm_counts[2] > res.arm_counts[0]
    assert res.steps == 1500
    assert res.cumulative_regret >= 0


def test_run_simulation_compare_modes():
    for mode in ("ucb", "eps", "greedy"):
        r = run_simulation([0.2, 0.8], steps=200, strategy=mode, seed=3)
        assert sum(r.arm_counts) == 200


def test_run_simulation_validation():
    with pytest.raises(ValueError):
        run_simulation([1.0], steps=0)
    with pytest.raises(ValueError):
        run_simulation([1.0], steps=5, strategy="nope")


def test_renderers():
    r = run_simulation([0.0, 1.0], steps=50, seed=0)
    assert "Total reward" in render_text([r])
    assert render_json([r]).strip().startswith("[")
