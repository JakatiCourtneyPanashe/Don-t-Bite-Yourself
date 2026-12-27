import numpy as np

from snake_game import (
    Action,
    ActionPolicy,
    GameConfig,
    SnakeEnv,
    run_action_sequence,
    run_episode,
)


class StraightPolicy:
    def __init__(self) -> None:
        self.observed_shapes: list[tuple[int, ...]] = []

    def act(self, state: np.ndarray) -> Action:
        self.observed_shapes.append(state.shape)
        return 0


def test_policy_protocol_accepts_state_to_action_agent() -> None:
    policy: ActionPolicy = StraightPolicy()
    env = SnakeEnv(GameConfig(width=3, height=2))

    result = run_episode(env, policy, seed=7)

    assert policy.observed_shapes == [(11,)]
    assert result.actions == (0,)
    assert result.rewards == (-10.0,)
    assert result.episode_return == -10
    assert result.info["end_reason"] == "wall"
    assert result.info["steps"] == 1


def test_generic_episode_runner_logs_when_no_action_is_safe() -> None:
    class TrappedStartEnv(SnakeEnv):
        def reset(self, seed: int | None = None):
            if seed is not None:
                self.rng = np.random.default_rng(seed)
            return self.set_state([(0, 0), (1, 0), (2, 0)], "left", (3, 0))

    env = TrappedStartEnv(GameConfig(width=4, height=1))

    result = run_episode(env, StraightPolicy())

    assert result.no_safe_action_steps == (0,)
    assert len(result.actions) == 1
    assert result.info["end_reason"] == "wall"


def test_action_sequence_replay_uses_the_same_environment_contract() -> None:
    env = SnakeEnv(GameConfig(width=3, height=2))

    result = run_action_sequence(env, [0], seed=7)

    assert result.actions == (0,)
    assert result.info["end_reason"] == "wall"
    assert result.episode_return == -10
