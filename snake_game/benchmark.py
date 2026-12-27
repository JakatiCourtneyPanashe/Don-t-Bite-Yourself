"""Headless Snake environment throughput check."""

import argparse
from collections.abc import Sequence
import time

import numpy as np

from snake_game import GameConfig, SnakeEnv


def run_benchmark(
    steps: int,
    seed: int = 0,
    config: GameConfig | None = None,
) -> dict[str, int | float]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    env = SnakeEnv(config or GameConfig())
    env.reset(seed=seed)
    action_rng = np.random.default_rng(
        np.random.SeedSequence([seed, 1]).generate_state(1)[0]
    )
    started = time.perf_counter()
    for _ in range(steps):
        if env.ended:
            env.reset()
        action = int(action_rng.integers(0, 3))
        env.step(action)
    elapsed_seconds = time.perf_counter() - started
    return {
        "steps": steps,
        "elapsed_seconds": elapsed_seconds,
        "steps_per_second": steps / elapsed_seconds,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure headless environment speed.")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--height", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(
            steps=args.steps,
            seed=args.seed,
            config=GameConfig(width=args.width, height=args.height),
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Environment steps: {result['steps']}")
    print(f"Elapsed seconds: {result['elapsed_seconds']:.6f}")
    print(f"Steps per second: {result['steps_per_second']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
