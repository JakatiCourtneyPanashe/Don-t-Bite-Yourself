"""Small DQN model and inference helpers for the Snake environment."""

import math

import numpy as np
import torch
from torch import Tensor, nn

from snake_game.environment import Action, State

_ACTIONS: tuple[Action, ...] = (0, 1, 2)


class QNetwork(nn.Module):
    """An 11- or 14-input, 64-hidden-unit network with three action values."""

    def __init__(self, input_size: int = 11) -> None:
        super().__init__()
        if input_size not in (11, 14):
            raise ValueError("input_size must be 11 or 14")
        self.input_size = input_size
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, state: Tensor) -> Tensor:
        return self.layers(state.to(dtype=torch.float32))


class DQNPolicy:
    """Greedy policy implementing the shared Snake ActionPolicy interface."""

    def __init__(self, model: QNetwork, device: torch.device) -> None:
        self.model = model
        self.device = device

    def act(self, state: State) -> Action:
        values = torch.as_tensor(
            np.asarray(state, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            action_index = int(self.model(values).argmax(dim=1).item())
        return _ACTIONS[action_index]


def epsilon_by_step(
    step: int,
    start: float = 1.0,
    end: float = 0.05,
    decay_steps: int = 50_000,
) -> float:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if isinstance(decay_steps, bool) or not isinstance(decay_steps, int):
        raise ValueError("decay_steps must be a positive integer")
    if decay_steps < 1:
        raise ValueError("decay_steps must be a positive integer")
    if not math.isfinite(start) or not math.isfinite(end) or start < end:
        raise ValueError("epsilon values must be finite and start must be >= end")
    fraction = min(step / decay_steps, 1.0)
    return start + fraction * (end - start)


@torch.no_grad()
def compute_td_targets(
    rewards: Tensor,
    next_q_values: Tensor,
    terminals: Tensor,
    gamma: float = 0.95,
) -> Tensor:
    """Bootstrap through truncation, masking only true terminal transitions."""
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")
    next_values = next_q_values.max(dim=1).values
    nonterminal = (~terminals.to(dtype=torch.bool)).to(dtype=rewards.dtype)
    return rewards + gamma * next_values * nonterminal
