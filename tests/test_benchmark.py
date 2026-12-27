import pytest

from snake_game import GameConfig
from snake_game.benchmark import run_benchmark


def test_benchmark_reports_requested_positive_step_rate() -> None:
    result = run_benchmark(500, seed=3, config=GameConfig(width=8, height=8))

    assert result["steps"] == 500
    assert result["elapsed_seconds"] > 0
    assert result["steps_per_second"] > 0


@pytest.mark.parametrize(("steps", "seed"), [(0, 0), (-1, 0), (1, -1), (True, 0)])
def test_benchmark_rejects_invalid_arguments(steps: int, seed: int) -> None:
    with pytest.raises(ValueError):
        run_benchmark(steps, seed)
