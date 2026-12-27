"""Reproducible headless baseline runner and CSV reporting."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from collections.abc import Callable, Sequence

import numpy as np

from snake_game import FeatureMode, GameConfig, SnakeEnv
from snake_game.agent_api import ActionPolicy, run_episode
from snake_game.policies import RandomPolicy, SafeRandomPolicy

_CSV_FIELDS = (
    "run_id",
    "episode_index",
    "policy",
    "environment_seed",
    "policy_seed",
    "config_json",
    "score",
    "food_count",
    "episode_return",
    "survival_steps",
    "final_length",
    "end_reason",
    "no_safe_action_steps",
    "elapsed_seconds",
    "action_log",
)
_POLICY_STREAMS = {"random": 1, "safe-random": 2}
_END_REASONS = ("wall", "self", "timeout", "win")


def _derived_seed(master_seed: int, episode_index: int, stream: int) -> int:
    value = np.random.SeedSequence([master_seed, episode_index, stream])
    return int(value.generate_state(1, dtype=np.uint64)[0])


def _run_episode(
    policy_name: str,
    config: GameConfig,
    master_seed: int,
    episode_index: int,
    environment_seed: int | None = None,
) -> dict[str, object]:
    if environment_seed is None:
        environment_seed = _derived_seed(master_seed, episode_index, 0)
    policy_seed = _derived_seed(
        master_seed, episode_index, _POLICY_STREAMS[policy_name]
    )
    env = SnakeEnv(config)
    policy_rng = np.random.default_rng(policy_seed)
    if policy_name == "random":
        policy = RandomPolicy(policy_rng)
    else:
        policy = SafeRandomPolicy(policy_rng)

    started = time.perf_counter()
    result = run_episode(env, policy, seed=environment_seed)
    elapsed_seconds = time.perf_counter() - started

    return {
        "episode_index": episode_index,
        "policy": policy_name,
        "environment_seed": environment_seed,
        "policy_seed": policy_seed,
        "config_json": json.dumps(asdict(config), sort_keys=True),
        "score": int(result.info["score"]),
        "food_count": int(result.info["score"]),
        "episode_return": result.episode_return,
        "survival_steps": int(result.info["steps"]),
        "final_length": int(result.info["length"]),
        "end_reason": str(result.info["end_reason"]),
        "no_safe_action_steps": json.dumps(result.no_safe_action_steps),
        "elapsed_seconds": f"{elapsed_seconds:.6f}",
        "action_log": json.dumps(result.actions, separators=(",", ":")),
    }


def run_agent_experiment(
    agent_name: str,
    agent_factory: Callable[[np.random.Generator], ActionPolicy],
    episodes: int,
    master_seed: int,
    config: GameConfig,
    output_path: str | Path,
    *,
    environment_seeds: Sequence[int] | None = None,
    feature_mode: FeatureMode = "basic",
) -> list[dict[str, object]]:
    """Evaluate an injected agent factory without training.

    The factory is called once per episode with a seeded RNG. A trained policy
    can capture fixed model weights in the factory closure.
    """
    if not agent_name or agent_name in _POLICY_STREAMS:
        raise ValueError("agent_name must be a non-empty name distinct from baselines")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if environment_seeds is not None:
        if len(environment_seeds) != episodes:
            raise ValueError("environment_seeds must contain one seed per episode")
        if any(
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
            for seed in environment_seeds
        ):
            raise ValueError("environment seeds must be non-negative integers")

    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError("output path must have a .csv extension")
    if path.exists():
        raise FileExistsError(f"output file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(asdict(config), sort_keys=True)
    records: list[dict[str, object]] = []
    for episode_index in range(episodes):
        environment_seed = (
            int(environment_seeds[episode_index])
            if environment_seeds is not None
            else _derived_seed(master_seed, episode_index, 0)
        )
        policy_seed = _derived_seed(master_seed, episode_index, 3)
        agent = agent_factory(np.random.default_rng(policy_seed))
        env = SnakeEnv(config, feature_mode=feature_mode)
        started = time.perf_counter()
        result = run_episode(env, agent, seed=environment_seed)
        elapsed_seconds = time.perf_counter() - started
        records.append({
            "run_id": path.stem,
            "episode_index": episode_index,
            "policy": agent_name,
            "environment_seed": environment_seed,
            "policy_seed": policy_seed,
            "config_json": config_json,
            "score": int(result.info["score"]),
            "food_count": int(result.info["score"]),
            "episode_return": result.episode_return,
            "survival_steps": int(result.info["steps"]),
            "final_length": int(result.info["length"]),
            "end_reason": str(result.info["end_reason"]),
            "no_safe_action_steps": json.dumps(
                result.no_safe_action_steps, separators=(",", ":")
            ),
            "elapsed_seconds": f"{elapsed_seconds:.6f}",
            "action_log": json.dumps(result.actions, separators=(",", ":")),
        })

    with path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print(format_summary(summarize(records)))
    print(f"CSV saved to {path}")
    return records


def summarize(records: Sequence[dict[str, object]]) -> dict[str, float | int]:
    if not records:
        raise ValueError("at least one episode record is required")
    scores = [int(record["score"]) for record in records]
    foods = [int(record["food_count"]) for record in records]
    returns = [float(record["episode_return"]) for record in records]
    steps = [int(record["survival_steps"]) for record in records]
    summary: dict[str, float | int] = {
        "episode_count": len(records),
        "mean_score": math.fsum(scores) / len(scores),
        "score_population_stddev": math.sqrt(
            math.fsum((score - math.fsum(scores) / len(scores)) ** 2 for score in scores)
            / len(scores)
        ),
        "best_score": max(scores),
        "mean_food_count": math.fsum(foods) / len(foods),
        "mean_episode_return": math.fsum(returns) / len(returns),
        "mean_survival_steps": math.fsum(steps) / len(steps),
        "no_safe_action_decisions": sum(
            len(json.loads(str(record["no_safe_action_steps"])))
            for record in records
        ),
        "episodes_with_no_safe_action": sum(
            bool(json.loads(str(record["no_safe_action_steps"])))
            for record in records
        ),
    }
    for reason in _END_REASONS:
        count = sum(record["end_reason"] == reason for record in records)
        summary[f"{reason}_count"] = count
        summary[f"{reason}_rate"] = count / len(records)
    return summary


def format_summary(summary: dict[str, float | int]) -> str:
    lines = [
        f"Episodes: {summary['episode_count']}",
        (
            f"Score: mean {summary['mean_score']:.3f}, "
            f"population SD {summary['score_population_stddev']:.3f}, "
            f"best {summary['best_score']}"
        ),
        (
            f"Food: mean {summary['mean_food_count']:.3f}; "
            f"episode return: mean {summary['mean_episode_return']:.3f}; "
            f"survival steps: mean {summary['mean_survival_steps']:.3f}"
        ),
        (
            "No-safe-action decisions: "
            f"{summary['no_safe_action_decisions']} across "
            f"{summary['episodes_with_no_safe_action']} episodes"
        ),
        "Environment endings:",
    ]
    for reason in _END_REASONS:
        lines.append(
            f"  {reason}: {summary[f'{reason}_count']} "
            f"({summary[f'{reason}_rate']:.1%})"
        )
    return "\n".join(lines)


def run_experiment(
    policy_name: str,
    episodes: int,
    master_seed: int,
    config: GameConfig,
    output_path: str | Path,
    *,
    environment_seeds: Sequence[int] | None = None,
) -> list[dict[str, object]]:
    if policy_name not in _POLICY_STREAMS:
        raise ValueError("policy must be random or safe-random")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if environment_seeds is not None:
        if len(environment_seeds) != episodes:
            raise ValueError("environment_seeds must contain one seed per episode")
        if any(
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
            for seed in environment_seeds
        ):
            raise ValueError("environment seeds must be non-negative integers")

    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError("output path must have a .csv extension")
    if path.exists():
        raise FileExistsError(f"output file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = path.stem
    records = [
        {
            "run_id": run_id,
            **_run_episode(
                policy_name,
                config,
                master_seed,
                episode_index,
                int(environment_seeds[episode_index])
                if environment_seeds is not None
                else None,
            ),
        }
        for episode_index in range(episodes)
    ]

    with path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print(format_summary(summarize(records)))
    print(f"CSV saved to {path}")
    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run seeded Snake baseline episodes.")
    parser.add_argument("--policy", choices=("random", "safe-random"), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--height", type=int, default=20)
    parser.add_argument("--food-reward", type=float, default=10.0)
    parser.add_argument("--death-reward", type=float, default=-10.0)
    parser.add_argument("--step-reward", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        config = GameConfig(
            width=args.width,
            height=args.height,
            food_reward=args.food_reward,
            death_reward=args.death_reward,
            step_reward=args.step_reward,
        )
        run_experiment(
            policy_name=args.policy,
            episodes=args.episodes,
            master_seed=args.seed,
            config=config,
            output_path=args.output,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
