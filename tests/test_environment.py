from copy import deepcopy

import numpy as np
import pytest

from snake_game import GameConfig, SnakeEnv


def test_reset_is_seeded_and_returns_eleven_binary_features() -> None:
    env = SnakeEnv()
    state, info = env.reset(seed=123)
    food = env.food
    repeated_state, repeated_info = env.reset(seed=123)

    assert state.shape == (11,)
    assert state.dtype == np.uint8
    assert set(state.tolist()) <= {0, 1}
    assert food == env.food
    assert repeated_state.tolist() == state.tolist()
    assert repeated_info == info
    assert info == {"score": 0, "steps": 0, "length": 3, "end_reason": "none"}
    assert env.heading == "right"


def test_reset_on_minimum_capacity_board_is_immediate_win() -> None:
    env = SnakeEnv(GameConfig(width=3, height=1))

    _, info = env.reset(seed=8)

    assert env.ended
    assert env.food is None
    assert info == {"score": 0, "steps": 0, "length": 3, "end_reason": "win"}


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"width": 2}, "width"),
        ({"height": 0}, "height"),
        ({"width": True}, "width"),
        ({"food_reward": float("nan")}, "food_reward"),
    ],
)
def test_config_rejects_invalid_values(config: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GameConfig(**config)


def test_relative_actions_update_heading_and_move() -> None:
    env = SnakeEnv()
    env.set_state([(3, 3), (2, 3), (1, 3)], "right", (6, 6))

    _, _, terminated, truncated, _ = env.step(1)

    assert not terminated
    assert not truncated
    assert env.heading == "up"
    assert env.snake[0] == (3, 2)


def test_state_heading_and_food_features_follow_documented_order() -> None:
    env = SnakeEnv()
    state, _ = env.set_state([(3, 3), (2, 3), (1, 3)], "right", (5, 1))

    assert state.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1]


def test_free_space_features_use_post_move_occupancy_and_action_order() -> None:
    env = SnakeEnv(
        GameConfig(width=5, height=5),
        feature_mode="free_space",
    )
    state, _ = env.set_state(
        [(4, 2), (3, 2), (2, 2), (1, 2), (0, 2)],
        "right",
        (4, 1),
    )

    assert state.shape == (14,)
    assert state.dtype == np.float32
    assert state[:11].tolist() == [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0]
    assert state[11:].tolist() == pytest.approx([0.0, 9 / 19, 1.0])


def test_free_space_feature_is_zero_for_self_collision_and_one_for_win() -> None:
    env = SnakeEnv(
        GameConfig(width=7, height=7),
        feature_mode="free_space",
    )
    state, _ = env.set_state(
        [(2, 2), (2, 3), (1, 3), (1, 2), (1, 1), (2, 1)],
        "left",
        (5, 5),
    )
    assert state[11] == 0.0

    winning_env = SnakeEnv(
        GameConfig(width=3, height=2),
        feature_mode="free_space",
    )
    winning_state, _ = winning_env.set_state(
        [(1, 1), (2, 1), (2, 0), (1, 0), (0, 0)],
        "down",
        (0, 1),
    )
    assert winning_state[13] == 1.0


def test_free_space_observation_does_not_change_seeded_environment_dynamics() -> None:
    config = GameConfig(width=5, height=5)
    snake = [(1, 1), (0, 1)]
    actions = (0, 1, 0, 2, 0, 1, 2, 0)
    for seed in (0, 17, 100):
        basic_env = SnakeEnv(config)
        free_env = SnakeEnv(config, feature_mode="free_space")
        basic_state, basic_info = basic_env.reset(seed=seed)
        free_state, free_info = free_env.reset(seed=seed)
        assert basic_state.dtype == np.uint8
        assert np.array_equal(basic_state, free_state[:11])
        assert basic_info == free_info
        assert basic_env.food == free_env.food

        free_rng_before = deepcopy(free_env.rng.bit_generator.state)
        assert free_env.state().shape == (14,)
        assert free_env.rng.bit_generator.state == free_rng_before

        basic_state, _ = basic_env.set_state(snake, "right", (2, 1))
        free_state, _ = free_env.set_state(snake, "right", (2, 1))
        assert np.array_equal(basic_state, free_state[:11])
        for action in actions:
            basic_result = basic_env.step(action)
            free_result = free_env.step(action)
            assert np.array_equal(basic_result[0], free_result[0][:11])
            assert basic_result[1:] == free_result[1:]
            assert basic_env.food == free_env.food
            if basic_result[2] or basic_result[3]:
                break


def test_feature_mode_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="feature_mode"):
        SnakeEnv(feature_mode="expanded")  # type: ignore[arg-type]


def test_wall_collision_terminates_without_moving_snake() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5))
    env.set_state([(0, 2), (1, 2), (2, 2)], "left", (4, 4))

    state, reward, terminated, truncated, info = env.step(0)

    assert terminated
    assert not truncated
    assert reward == -10
    assert info["end_reason"] == "wall"
    assert info["steps"] == 1
    assert env.snake == ((0, 2), (1, 2), (2, 2))
    assert state.shape == (11,)
    assert env.ended


def test_self_collision_terminates() -> None:
    env = SnakeEnv(GameConfig(width=7, height=7))
    env.set_state(
        [(2, 2), (2, 3), (1, 3), (1, 2), (1, 1), (2, 1)],
        "left",
        (5, 5),
    )

    _, reward, terminated, truncated, info = env.step(0)

    assert terminated
    assert not truncated
    assert reward == -10
    assert info["end_reason"] == "self"


@pytest.mark.parametrize("action", [-1, 3, 1.5, True, "left"])
def test_invalid_action_raises_value_error(action: object) -> None:
    env = SnakeEnv()
    with pytest.raises(ValueError):
        env.step(action)  # type: ignore[arg-type]


def test_step_after_termination_raises_runtime_error() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5))
    env.set_state([(0, 2), (1, 2), (2, 2)], "left", (4, 4))
    env.step(0)

    with pytest.raises(RuntimeError, match="episode has ended"):
        env.step(0)


def test_set_state_rejects_invalid_layout_and_food() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5))
    with pytest.raises(ValueError, match="sequence"):
        env.set_state(None, "right", (4, 4))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contiguous"):
        env.set_state([(0, 0), (2, 0)], "right", (4, 4))
    with pytest.raises(ValueError, match="empty"):
        env.set_state([(1, 1), (0, 1)], "right", (1, 1))
    with pytest.raises(ValueError, match="integer"):
        env.set_state([[1, 1], (0, 1)], "right", (4, 4))


def test_moving_into_vacating_tail_is_legal() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5))
    state, _ = env.set_state([(1, 1), (1, 2), (2, 2), (2, 1)], "right", (4, 4))

    _, reward, terminated, truncated, info = env.step(0)

    assert state[0] == 0
    assert reward == 0
    assert not terminated
    assert not truncated
    assert env.snake == ((2, 1), (1, 1), (1, 2), (2, 2))
    assert info["length"] == 4


def test_eating_grows_and_adds_food_and_step_rewards() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5, food_reward=10, step_reward=-0.25))
    env.set_state([(1, 1), (0, 1)], "right", (2, 1))

    _, reward, terminated, truncated, info = env.step(0)

    assert reward == 9.75
    assert not terminated
    assert not truncated
    assert info["score"] == 1
    assert info["length"] == 3
    assert env.snake == ((2, 1), (1, 1), (0, 1))
    assert env.food not in env.snake


def test_food_relocation_is_reproducible_and_uses_an_empty_cell() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5))

    env.reset(seed=2468)
    env.set_state([(1, 1), (0, 1)], "right", (2, 1))
    env.step(0)
    first_food = env.food

    env.reset(seed=2468)
    env.set_state([(1, 1), (0, 1)], "right", (2, 1))
    env.step(0)

    assert env.food == first_food
    assert env.food not in env.snake


def test_eating_last_empty_cell_ends_as_win() -> None:
    env = SnakeEnv(GameConfig(width=3, height=2))
    env.set_state(
        [(1, 1), (2, 1), (2, 0), (1, 0), (0, 0)],
        "down",
        (0, 1),
    )

    _, reward, terminated, truncated, info = env.step(2)

    assert reward == 10
    assert terminated
    assert not truncated
    assert info == {"score": 1, "steps": 1, "length": 6, "end_reason": "win"}
    assert env.food is None


def _cycle_action(env: SnakeEnv, next_cell: tuple[int, int]) -> int:
    head_x, head_y = env.snake[0]
    next_x, next_y = next_cell
    direction_for_delta = {
        (0, -1): "up",
        (1, 0): "right",
        (0, 1): "down",
        (-1, 0): "left",
    }
    next_heading = direction_for_delta[(next_x - head_x, next_y - head_y)]
    direction_order = ("up", "right", "down", "left")
    difference = (
        direction_order.index(next_heading) - direction_order.index(env.heading)
    ) % 4
    return {0: 0, 1: 2, 3: 1}[difference]


def test_timeout_occurs_exactly_at_capped_length_threshold() -> None:
    env = SnakeEnv(GameConfig(width=8, height=8))
    loop = (
        (2, 2), (3, 2), (4, 2), (5, 2),
        (5, 3), (5, 4), (5, 5), (4, 5),
        (3, 5), (2, 5), (2, 4), (2, 3),
    )
    env.set_state([(3, 2), (2, 2), (2, 3), (2, 4), (2, 5)], "right", (0, 0))

    for step_index in range(399):
        current_index = loop.index(env.snake[0])
        next_cell = loop[(current_index + 1) % len(loop)]
        _, _, terminated, truncated, _ = env.step(_cycle_action(env, next_cell))
        assert not terminated
        assert not truncated
        assert env.steps == step_index + 1

    current_index = loop.index(env.snake[0])
    next_cell = loop[(current_index + 1) % len(loop)]
    _, reward, terminated, truncated, info = env.step(_cycle_action(env, next_cell))

    assert reward == 0
    assert not terminated
    assert truncated
    assert info["steps"] == 400
    assert info["end_reason"] == "timeout"


def test_three_cell_snake_times_out_at_300_steps() -> None:
    env = SnakeEnv(GameConfig(width=8, height=8))
    loop = (
        (2, 2), (3, 2), (4, 2), (5, 2),
        (5, 3), (5, 4), (5, 5), (4, 5),
        (3, 5), (2, 5), (2, 4), (2, 3),
    )
    env.set_state([loop[0], loop[-1], loop[-2]], "right", (0, 0))

    for _ in range(299):
        current_index = loop.index(env.snake[0])
        next_cell = loop[(current_index + 1) % len(loop)]
        _, _, terminated, truncated, _ = env.step(_cycle_action(env, next_cell))
        assert not terminated
        assert not truncated

    current_index = loop.index(env.snake[0])
    next_cell = loop[(current_index + 1) % len(loop)]
    _, _, terminated, truncated, info = env.step(_cycle_action(env, next_cell))

    assert not terminated
    assert truncated
    assert info["steps"] == 300
    assert info["end_reason"] == "timeout"


def test_short_snake_timeout_is_not_reported_as_death() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5))
    loop = ((1, 1), (2, 1), (2, 2), (1, 2))
    env.set_state([(2, 1)], "right", (4, 4))

    for _ in range(100):
        current_index = loop.index(env.snake[0])
        next_cell = loop[(current_index + 1) % len(loop)]
        _, reward, terminated, truncated, info = env.step(_cycle_action(env, next_cell))

    assert reward == 0
    assert not terminated
    assert truncated
    assert info["end_reason"] == "timeout"
    with pytest.raises(RuntimeError, match="episode has ended"):
        env.step(0)


def test_eating_at_timeout_boundary_resets_the_no_food_counter() -> None:
    env = SnakeEnv(GameConfig(width=31, height=31))
    loop = (
        [(x, 0) for x in range(31)]
        + [(30, y) for y in range(1, 31)]
        + [(x, 30) for x in range(29, -1, -1)]
        + [(0, y) for y in range(29, 0, -1)]
    )
    env.set_state([loop[0]], "right", loop[100])

    for _ in range(100):
        current_index = loop.index(env.snake[0])
        next_cell = loop[(current_index + 1) % len(loop)]
        _, _, terminated, truncated, _ = env.step(_cycle_action(env, next_cell))

    assert not terminated
    assert not truncated
    assert env.score == 1
    assert len(env.snake) == 2
    assert env.end_reason == "none"


def test_collision_receives_death_reward_instead_of_step_reward() -> None:
    env = SnakeEnv(GameConfig(width=5, height=5, death_reward=-7, step_reward=-0.5))
    env.set_state([(0, 2), (1, 2), (2, 2)], "left", (4, 4))

    _, reward, terminated, truncated, _ = env.step(0)

    assert reward == -7
    assert terminated
    assert not truncated
