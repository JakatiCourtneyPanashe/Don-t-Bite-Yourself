import numpy as np

from snake_game import GameConfig, SnakeEnv
from snake_game.policies import RandomPolicy, SafeRandomPolicy


def test_random_policy_returns_valid_reproducible_actions() -> None:
    first = RandomPolicy(np.random.default_rng(42))
    second = RandomPolicy(np.random.default_rng(42))
    env = SnakeEnv()
    state, _ = env.reset(seed=5)

    first_actions = [first.act(state) for _ in range(50)]
    second_actions = [second.act(state) for _ in range(50)]

    assert first_actions == second_actions
    assert set(first_actions) <= {0, 1, 2}


def test_safe_random_policy_only_selects_safe_actions() -> None:
    env = SnakeEnv(GameConfig(width=7, height=7))
    env.set_state([(3, 3), (2, 3), (1, 3)], "right", (6, 6))
    policy = SafeRandomPolicy(np.random.default_rng(12))
    state = env.state()
    safe = set(env.safe_actions())

    assert safe
    assert all(policy.act(state) in safe for _ in range(50))


def test_safe_random_still_returns_an_action_when_trapped() -> None:
    env = SnakeEnv(GameConfig(width=4, height=1))
    env.set_state([(0, 0), (1, 0), (2, 0)], "left", (3, 0))
    policy = SafeRandomPolicy(np.random.default_rng(12))
    state = env.state()

    assert env.safe_actions() == ()
    action = policy.act(state)
    assert action in (0, 1, 2)

    _, reward, terminated, truncated, info = env.step(action)

    assert terminated
    assert not truncated
    assert reward == -10
    assert info["end_reason"] in ("wall", "self")


def test_safe_actions_include_vacating_tail_cell() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5))
    env.set_state([(1, 1), (1, 2), (2, 2), (2, 1)], "right", (4, 4))

    assert 0 in env.safe_actions()
