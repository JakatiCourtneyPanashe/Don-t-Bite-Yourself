"""Headless Snake environment with a compact binary state."""

from collections.abc import Sequence
from typing import Literal, TypeAlias

import numpy as np

from snake_game.config import GameConfig

Action: TypeAlias = Literal[0, 1, 2]
Direction: TypeAlias = Literal["up", "down", "left", "right"]
EndReason: TypeAlias = Literal["none", "wall", "self", "timeout", "win"]
FeatureMode: TypeAlias = Literal["basic", "free_space"]
State: TypeAlias = np.ndarray

_DIRECTIONS: tuple[Direction, ...] = ("up", "right", "down", "left")
_VECTORS: dict[Direction, tuple[int, int]] = {
    "up": (0, -1),
    "right": (1, 0),
    "down": (0, 1),
    "left": (-1, 0),
}
_RELATIVE_ACTIONS = (0, -1, 1)


class SnakeEnv:
    """A seeded, headless Snake game with relative actions."""

    def __init__(
        self,
        config: GameConfig | None = None,
        *,
        feature_mode: FeatureMode = "basic",
    ) -> None:
        if feature_mode not in ("basic", "free_space"):
            raise ValueError("feature_mode must be basic or free_space")
        self.config = config or GameConfig()
        self.feature_mode = feature_mode
        self.rng = np.random.default_rng()
        self._snake: list[tuple[int, int]] = []
        self._heading: Direction = "right"
        self._food: tuple[int, int] | None = None
        self._score = 0
        self._steps = 0
        self._steps_without_food = 0
        self._end_reason: EndReason = "none"
        self._terminated = False
        self._truncated = False
        self.reset()

    @property
    def snake(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._snake)

    @property
    def heading(self) -> Direction:
        return self._heading

    @property
    def food(self) -> tuple[int, int] | None:
        return self._food

    @property
    def score(self) -> int:
        return self._score

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def end_reason(self) -> EndReason:
        return self._end_reason

    @property
    def ended(self) -> bool:
        return self._terminated or self._truncated

    def reset(self, seed: int | None = None) -> tuple[State, dict[str, object]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        head_x = max(2, self.config.width // 2)
        head_y = self.config.height // 2
        self._snake = [(head_x - offset, head_y) for offset in range(3)]
        self._heading = "right"
        self._score = 0
        self._steps = 0
        self._steps_without_food = 0
        self._end_reason = "none"
        self._terminated = False
        self._truncated = False
        self._food = self._spawn_food()
        if self._food is None:
            self._terminated = True
            self._end_reason = "win"
        return self.state(), self._info()

    def set_state(
        self,
        snake: Sequence[tuple[int, int]],
        heading: Direction,
        food: tuple[int, int] | None,
    ) -> tuple[State, dict[str, object]]:
        if isinstance(snake, (str, bytes)) or not isinstance(snake, Sequence):
            raise ValueError("snake must be a sequence of integer (x, y) tuples")
        cells = list(snake)
        if not cells:
            raise ValueError("snake must contain at least one cell")
        if heading not in _DIRECTIONS:
            raise ValueError("heading must be up, down, left, or right")
        for cell in cells:
            if (
                not isinstance(cell, tuple)
                or len(cell) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in cell)
            ):
                raise ValueError("snake cells must be integer (x, y) tuples")
            x, y = cell
            if not (0 <= x < self.config.width and 0 <= y < self.config.height):
                raise ValueError("snake cells must be within the board")
        if len(set(cells)) != len(cells):
            raise ValueError("snake cells must be unique")
        for first, second in zip(cells, cells[1:]):
            if abs(first[0] - second[0]) + abs(first[1] - second[1]) != 1:
                raise ValueError("snake cells must be orthogonally contiguous")

        if len(cells) > self.config.width * self.config.height:
            raise ValueError("snake cannot exceed board capacity")
        if food is None:
            if len(cells) != self.config.width * self.config.height:
                raise ValueError("food may be None only when the board is full")
        else:
            if (
                not isinstance(food, tuple)
                or len(food) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in food)
            ):
                raise ValueError("food must be an integer (x, y) tuple or None")
            x, y = food
            if not (0 <= x < self.config.width and 0 <= y < self.config.height):
                raise ValueError("food must be within the board")
            if food in cells:
                raise ValueError("food must be on an empty cell")

        self._snake = cells
        self._heading = heading
        self._food = food
        self._score = 0
        self._steps = 0
        self._steps_without_food = 0
        self._terminated = food is None
        self._truncated = False
        self._end_reason = "win" if food is None else "none"
        return self.state(), self._info()

    def step(
        self, action: Action
    ) -> tuple[State, float, bool, bool, dict[str, object]]:
        if self.ended:
            raise RuntimeError("episode has ended; call reset before stepping again")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError("action must be 0 (straight), 1 (left), or 2 (right)")
        if int(action) not in (0, 1, 2):
            raise ValueError("action must be 0 (straight), 1 (left), or 2 (right)")

        direction_index = _DIRECTIONS.index(self._heading)
        new_index = (direction_index + _RELATIVE_ACTIONS[int(action)]) % 4
        new_heading = _DIRECTIONS[new_index]
        dx, dy = _VECTORS[new_heading]
        head_x, head_y = self._snake[0]
        destination = (head_x + dx, head_y + dy)
        eating = destination == self._food

        x, y = destination
        if not (0 <= x < self.config.width and 0 <= y < self.config.height):
            self._steps += 1
            self._terminated = True
            self._end_reason = "wall"
            return self.state(), float(self.config.death_reward), True, False, self._info()

        occupied = self._snake if eating else self._snake[:-1]
        if destination in occupied:
            self._steps += 1
            self._terminated = True
            self._end_reason = "self"
            return self.state(), float(self.config.death_reward), True, False, self._info()

        self._heading = new_heading
        self._snake.insert(0, destination)
        if eating:
            self._score += 1
            self._steps_without_food = 0
            self._food = self._spawn_food()
        else:
            self._snake.pop()
            self._steps_without_food += 1
        self._steps += 1

        reward = float(self.config.step_reward)
        if eating:
            reward += float(self.config.food_reward)
            if self._food is None:
                self._terminated = True
                self._end_reason = "win"
                return self.state(), reward, True, False, self._info()
        elif self._steps_without_food >= min(100 * len(self._snake), 400):
            self._truncated = True
            self._end_reason = "timeout"
            return self.state(), reward, False, True, self._info()
        return self.state(), reward, False, False, self._info()

    def safe_actions(self) -> tuple[Action, ...]:
        if self.ended:
            return ()
        safe: list[Action] = []
        direction_index = _DIRECTIONS.index(self._heading)
        for action in (0, 1, 2):
            next_heading = _DIRECTIONS[
                (direction_index + _RELATIVE_ACTIONS[action]) % 4
            ]
            dx, dy = _VECTORS[next_heading]
            head_x, head_y = self._snake[0]
            x, y = head_x + dx, head_y + dy
            destination = (x, y)
            if not (0 <= x < self.config.width and 0 <= y < self.config.height):
                continue
            eating = destination == self._food
            occupied = self._snake if eating else self._snake[:-1]
            if destination not in occupied:
                safe.append(action)
        return tuple(safe)  # type: ignore[return-value]

    def state(self) -> State:
        head_x, head_y = self._snake[0]
        direction_index = _DIRECTIONS.index(self._heading)
        danger: list[int] = []
        for relative in (0, -1, 1):
            direction = _DIRECTIONS[(direction_index + relative) % 4]
            dx, dy = _VECTORS[direction]
            x, y = head_x + dx, head_y + dy
            destination = (x, y)
            if not (0 <= x < self.config.width and 0 <= y < self.config.height):
                danger.append(1)
                continue
            eating = destination == self._food
            occupied = self._snake if eating else self._snake[:-1]
            danger.append(int(destination in occupied))

        heading_features = [int(self._heading == direction) for direction in (
            "up", "down", "left", "right"
        )]
        if self._food is None:
            food_features = [0, 0, 0, 0]
        else:
            food_x, food_y = self._food
            food_features = [
                int(food_y < head_y),
                int(food_y > head_y),
                int(food_x < head_x),
                int(food_x > head_x),
            ]
        basic_state = np.asarray(
            danger + heading_features + food_features, dtype=np.uint8
        )
        if self.feature_mode == "basic":
            return basic_state
        free_space_features = [
            self._reachable_empty_fraction(action) for action in (0, 1, 2)
        ]
        return np.concatenate((
            basic_state.astype(np.float32),
            np.asarray(free_space_features, dtype=np.float32),
        ))

    def _reachable_empty_fraction(self, action: Action) -> float:
        direction_index = _DIRECTIONS.index(self._heading)
        next_heading = _DIRECTIONS[
            (direction_index + _RELATIVE_ACTIONS[action]) % 4
        ]
        dx, dy = _VECTORS[next_heading]
        head_x, head_y = self._snake[0]
        destination = (head_x + dx, head_y + dy)
        x, y = destination
        if not (0 <= x < self.config.width and 0 <= y < self.config.height):
            return 0.0

        eating = destination == self._food
        occupied_before_move = self._snake if eating else self._snake[:-1]
        if destination in occupied_before_move:
            return 0.0

        if eating:
            next_snake = [destination, *self._snake]
        else:
            next_snake = [destination, *self._snake[:-1]]
        occupied = set(next_snake)
        empty_cells = {
            (cell_x, cell_y)
            for cell_y in range(self.config.height)
            for cell_x in range(self.config.width)
            if (cell_x, cell_y) not in occupied
        }
        if not empty_cells:
            return 1.0 if eating else 0.0

        visited = {destination}
        pending = [destination]
        reachable_empty_cells = 0
        while pending:
            current_x, current_y = pending.pop()
            for neighbor in (
                (current_x, current_y - 1),
                (current_x + 1, current_y),
                (current_x, current_y + 1),
                (current_x - 1, current_y),
            ):
                neighbor_x, neighbor_y = neighbor
                if (
                    0 <= neighbor_x < self.config.width
                    and 0 <= neighbor_y < self.config.height
                    and neighbor not in occupied
                    and neighbor not in visited
                ):
                    visited.add(neighbor)
                    pending.append(neighbor)
                    reachable_empty_cells += 1
        return reachable_empty_cells / len(empty_cells)

    def _spawn_food(self) -> tuple[int, int] | None:
        occupied = set(self._snake)
        empty = [
            (x, y)
            for y in range(self.config.height)
            for x in range(self.config.width)
            if (x, y) not in occupied
        ]
        if not empty:
            return None
        return empty[int(self.rng.integers(len(empty)))]

    def _info(self) -> dict[str, object]:
        return {
            "score": self._score,
            "steps": self._steps,
            "length": len(self._snake),
            "end_reason": self._end_reason,
        }
