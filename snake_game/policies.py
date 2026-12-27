"""Simple baseline policies for the Snake environment."""

from dataclasses import dataclass

import numpy as np

from snake_game.agent_api import ActionPolicy
from snake_game.environment import Action, State

_ACTIONS: tuple[Action, ...] = (0, 1, 2)


@dataclass
class RandomPolicy(ActionPolicy):
    rng: np.random.Generator

    def act(self, state: State) -> Action:
        del state
        return _ACTIONS[int(self.rng.integers(len(_ACTIONS)))]


@dataclass
class SafeRandomPolicy(ActionPolicy):
    rng: np.random.Generator

    def act(self, state: State) -> Action:
        safe = tuple(index for index, danger in enumerate(state[:3]) if danger == 0)
        if not safe:
            return _ACTIONS[int(self.rng.integers(len(_ACTIONS)))]
        return safe[int(self.rng.integers(len(safe)))]
