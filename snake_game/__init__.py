"""Snake environment and baseline agents for the AI course project."""

from snake_game.config import GameConfig
from snake_game.agent_api import (
    ActionPolicy,
    EpisodeResult,
    run_action_sequence,
    run_episode,
)
from snake_game.environment import Action, Direction, FeatureMode, SnakeEnv, State

__all__ = [
    "Action",
    "ActionPolicy",
    "Direction",
    "EpisodeResult",
    "FeatureMode",
    "GameConfig",
    "SnakeEnv",
    "State",
    "run_action_sequence",
    "run_episode",
]
