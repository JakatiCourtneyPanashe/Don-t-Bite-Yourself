import numpy as np
import pytest
import torch

from snake_game.dqn import DQNPolicy, QNetwork, compute_td_targets, epsilon_by_step


def test_td_targets_keep_timeout_bootstrap_but_mask_true_terminals() -> None:
    rewards = torch.tensor([2.0, 3.0], requires_grad=True)
    next_q_values = torch.tensor(
        [[1.0, 5.0, 2.0], [4.0, 1.0, 3.0]], requires_grad=True
    )
    terminals = torch.tensor([False, True])

    targets = compute_td_targets(rewards, next_q_values, terminals, gamma=0.95)

    assert targets.tolist() == pytest.approx([6.75, 3.0])
    assert not targets.requires_grad
    assert rewards.grad is None
    assert next_q_values.grad is None


def test_epsilon_schedule_decays_linearly_and_stays_at_minimum() -> None:
    assert epsilon_by_step(0) == 1.0
    assert epsilon_by_step(25_000) == pytest.approx(0.525)
    assert epsilon_by_step(50_000) == pytest.approx(0.05)
    assert epsilon_by_step(70_000) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="step"):
        epsilon_by_step(-1)


def test_network_and_policy_convert_uint8_state_to_float32() -> None:
    model = QNetwork()
    state = np.zeros(11, dtype=np.uint8)

    values = model(torch.as_tensor(state).unsqueeze(0))
    action = DQNPolicy(model, torch.device("cpu")).act(state)

    assert values.shape == (1, 3)
    assert values.dtype == torch.float32
    assert action in (0, 1, 2)


def test_free_space_network_accepts_fourteen_features() -> None:
    model = QNetwork(input_size=14)
    state = torch.zeros((1, 14), dtype=torch.float32)

    assert model(state).shape == (1, 3)
