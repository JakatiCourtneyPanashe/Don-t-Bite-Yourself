"""Validated configuration for the Snake environment."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GameConfig:
    width: int = 20
    height: int = 20
    food_reward: float = 10.0
    death_reward: float = -10.0
    step_reward: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.width, bool) or not isinstance(self.width, int):
            raise ValueError("width must be an integer")
        if isinstance(self.height, bool) or not isinstance(self.height, int):
            raise ValueError("height must be an integer")
        if self.width < 3:
            raise ValueError("width must be at least 3")
        if self.height < 1:
            raise ValueError("height must be at least 1")
        for name in ("food_reward", "death_reward", "step_reward"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
