import numpy as np
import pytest

from snake_game.replay_buffer import ReplayBuffer


def test_replay_buffer_overwrites_oldest_and_keeps_timeout_next_state() -> None:
    replay = ReplayBuffer(capacity=2)
    first_state = np.zeros(11, dtype=np.uint8)
    timeout_next_state = np.ones(11, dtype=np.uint8)
    replay.add(first_state, 0, 1.0, timeout_next_state, terminal=False)
    first_state[:] = 1
    timeout_batch = replay.sample(1, np.random.default_rng(1))
    assert np.array_equal(timeout_batch.states[0], np.zeros(11, dtype=np.uint8))
    assert np.array_equal(
        timeout_batch.next_states[0], np.ones(11, dtype=np.uint8)
    )
    assert not timeout_batch.terminals[0]

    replay.add(
        np.ones(11, dtype=np.uint8),
        1,
        2.0,
        np.zeros(11, dtype=np.uint8),
        terminal=True,
    )
    replay.add(np.ones(11, dtype=np.uint8), 2, 3.0, first_state, terminal=False)

    batch = replay.sample(2, np.random.default_rng(7))

    assert len(replay) == 2
    assert set(batch.actions.tolist()) == {1, 2}
    assert 0 not in batch.rewards
    assert batch.states.dtype == np.uint8


def test_replay_sampling_is_seeded_uniform_without_replacement() -> None:
    replay = ReplayBuffer(capacity=4)
    for action in range(3):
        state = np.zeros(11, dtype=np.uint8)
        replay.add(state, action, float(action), state, terminal=False)

    first = replay.sample(3, np.random.default_rng(42))
    repeated = replay.sample(3, np.random.default_rng(42))

    assert first.actions.tolist() == repeated.actions.tolist()
    assert sorted(first.actions.tolist()) == [0, 1, 2]


def test_replay_validates_capacity_batch_size_and_state_shape() -> None:
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(0)
    replay = ReplayBuffer(2)
    with pytest.raises(ValueError, match="shape"):
        replay.add(np.zeros(10), 0, 0.0, np.zeros(11), terminal=False)
    with pytest.raises(ValueError, match="buffer size"):
        replay.sample(1, np.random.default_rng(0))


def test_replay_buffer_accepts_fourteen_features_and_fractional_ratios() -> None:
    replay = ReplayBuffer(capacity=2, state_size=14)
    state = np.asarray([0] * 11 + [0.0, 0.5, 1.0], dtype=np.float32)
    replay.add(state, 1, 1.0, state, terminal=False)

    batch = replay.sample(1, np.random.default_rng(0))

    assert batch.states.shape == (1, 14)
    assert batch.states.dtype == np.float32
    assert batch.states[0, 12] == pytest.approx(0.5)
