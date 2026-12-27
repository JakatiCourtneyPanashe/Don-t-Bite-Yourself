"""Uniform experience replay for the DQN trainer."""

from dataclasses import dataclass

import numpy as np

from snake_game.environment import Action, State

@dataclass(frozen=True)
class ReplayBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminals: np.ndarray


@dataclass(frozen=True)
class _Transition:
    state: np.ndarray
    action: Action
    reward: float
    next_state: np.ndarray
    terminal: bool


class ReplayBuffer:
    """A fixed-capacity circular buffer sampled uniformly without replacement."""

    def __init__(self, capacity: int, state_size: int = 11) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if state_size not in (11, 14):
            raise ValueError("state_size must be 11 or 14")
        self.capacity = capacity
        self.state_size = state_size
        self._transitions: list[_Transition] = []
        self._next_index = 0

    def __len__(self) -> int:
        return len(self._transitions)

    def add(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
        terminal: bool,
    ) -> None:
        if (
            isinstance(action, bool)
            or not isinstance(action, (int, np.integer))
            or int(action) not in (0, 1, 2)
        ):
            raise ValueError("action must be 0, 1, or 2")
        if isinstance(terminal, np.bool_):
            terminal = bool(terminal)
        if not isinstance(terminal, bool):
            raise ValueError("terminal must be a boolean")
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise ValueError("reward must be a finite number")
        if not np.isfinite(reward):
            raise ValueError("reward must be a finite number")
        state_array = self._validated_state(state)
        next_state_array = self._validated_state(next_state)
        state_dtype = np.uint8 if self.state_size == 11 else np.float32
        transition = _Transition(
            state=state_array.astype(state_dtype, copy=True),
            action=int(action),
            reward=float(reward),
            next_state=next_state_array.astype(state_dtype, copy=True),
            terminal=terminal,
        )
        if len(self._transitions) < self.capacity:
            self._transitions.append(transition)
        else:
            self._transitions[self._next_index] = transition
        self._next_index = (self._next_index + 1) % self.capacity

    def sample(self, batch_size: int, rng: np.random.Generator) -> ReplayBatch:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be a positive integer")
        if batch_size < 1 or batch_size > len(self._transitions):
            raise ValueError("batch_size must be between 1 and the buffer size")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a NumPy Generator")
        indexes = rng.choice(len(self._transitions), size=batch_size, replace=False)
        transitions = [self._transitions[int(index)] for index in indexes]
        return ReplayBatch(
            states=np.stack([item.state for item in transitions]),
            actions=np.asarray([item.action for item in transitions], dtype=np.int64),
            rewards=np.asarray([item.reward for item in transitions], dtype=np.float32),
            next_states=np.stack([item.next_state for item in transitions]),
            terminals=np.asarray([item.terminal for item in transitions], dtype=np.bool_),
        )

    def _validated_state(self, state: State) -> np.ndarray:
        value = np.asarray(state)
        if value.shape != (self.state_size,):
            raise ValueError(f"state must have shape ({self.state_size},)")
        if self.state_size == 11:
            if not np.isin(value, (0, 1)).all():
                raise ValueError("state must contain only 0 and 1")
            return value.astype(np.uint8, copy=False)
        if (
            not np.isin(value[:11], (0, 1)).all()
            or not np.isfinite(value).all()
            or np.any(value[11:] < 0)
            or np.any(value[11:] > 1)
        ):
            raise ValueError("14-feature states need binary base features and ratios in [0, 1]")
        return value.astype(np.float32, copy=False)
