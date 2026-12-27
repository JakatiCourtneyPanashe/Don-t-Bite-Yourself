"""Shared inference interface for baseline and future learned agents."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from snake_game.environment import Action, SnakeEnv, State


class ActionPolicy(Protocol):
    """Select one of the environment's three relative actions from its state."""

    def act(self, state: State) -> Action:
        """Return a legal action index for the supplied observation."""


@dataclass(frozen=True)
class EpisodeResult:
    """Recorded interaction from one complete episode; contains no training logic."""

    actions: tuple[Action, ...]
    rewards: tuple[float, ...]
    no_safe_action_steps: tuple[int, ...]
    final_state: State
    info: dict[str, object]

    @property
    def episode_return(self) -> float:
        return math.fsum(self.rewards)


def run_episode(
    env: SnakeEnv,
    policy: ActionPolicy,
    seed: int | None = None,
) -> EpisodeResult:
    """Run a policy to an environment end and return its replayable interaction."""
    state, info = env.reset(seed=seed)
    actions: list[Action] = []
    rewards: list[float] = []
    no_safe_action_steps: list[int] = []

    while not env.ended:
        if not bool(np.any(state[:3] == 0)):
            no_safe_action_steps.append(len(actions))
        action = policy.act(state)
        state, reward, _, _, info = env.step(action)
        actions.append(action)
        rewards.append(reward)

    return EpisodeResult(
        actions=tuple(actions),
        rewards=tuple(rewards),
        no_safe_action_steps=tuple(no_safe_action_steps),
        final_state=state,
        info=info,
    )


def run_action_sequence(
    env: SnakeEnv,
    actions: Sequence[Action],
    seed: int | None = None,
) -> EpisodeResult:
    """Replay supplied actions through the unchanged environment interface."""
    class _SequencePolicy:
        def __init__(self, sequence: Sequence[Action]) -> None:
            self._actions = iter(sequence)

        def act(self, state: State) -> Action:
            del state
            try:
                return next(self._actions)
            except StopIteration as exc:
                raise RuntimeError("action sequence ended before the episode") from exc

    return run_episode(env, _SequencePolicy(actions), seed=seed)
