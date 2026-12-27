"""Final evaluation of saved Snake checkpoints and random baselines."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import statistics
from typing import TypeAlias

import numpy as np
import torch

from snake_game import ActionPolicy, FeatureMode, GameConfig, SnakeEnv, run_episode
from snake_game.dqn import DQNPolicy, QNetwork
from snake_game.policies import RandomPolicy, SafeRandomPolicy

FINAL_ENVIRONMENT_SEEDS = tuple(range(20_000, 20_100))
REPLICATE_SEEDS = (0, 1, 2, 3, 4)
END_REASONS = ("wall", "self", "timeout", "win")
DEFAULT_OUTPUT_DIR = Path("results/final_test_20000_20099_20261226")


@dataclass(frozen=True)
class ModelSource:
    method: str
    output_dir: Path
    feature_mode: FeatureMode


MODEL_SOURCES = (
    ModelSource(
        "DQN basic",
        Path("results/dqn_full_cpu_user_20261223"),
        "basic",
    ),
    ModelSource(
        "DQN free_space Adam",
        Path("results/dqn_free_space_full_manual_20261223"),
        "free_space",
    ),
    ModelSource(
        "DQN free_space SGD lr=0.01",
        Path("results/dqn_free_space_sgd_lr0.01"),
        "free_space",
    ),
    ModelSource(
        "GA free_space",
        Path("results/ga_free_space"),
        "free_space",
    ),
    ModelSource(
        "GA free_space 6m",
        Path("results/ga_free_space_6m"),
        "free_space",
    ),
)

PolicyFactory: TypeAlias = type[RandomPolicy] | type[SafeRandomPolicy]
_BASELINE_SOURCES: tuple[tuple[str, PolicyFactory, int], ...] = (
    ("random", RandomPolicy, 1),
    ("safe-random", SafeRandomPolicy, 2),
)


def _load_checkpoint_policy(
    checkpoint_path: Path,
    expected_mode: FeatureMode,
) -> DQNPolicy:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"checkpoint must contain a dictionary: {checkpoint_path}")
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"checkpoint is missing model_state_dict: {checkpoint_path}")
    input_size = checkpoint.get("input_size", 11)
    if input_size not in (11, 14):
        raise ValueError(f"unsupported input_size in {checkpoint_path}")
    feature_mode = checkpoint.get(
        "feature_mode", "basic" if input_size == 11 else "free_space"
    )
    expected_input_size = 11 if expected_mode == "basic" else 14
    if feature_mode != expected_mode or input_size != expected_input_size:
        raise ValueError(
            f"checkpoint mode/size mismatch in {checkpoint_path}: "
            f"{feature_mode}/{input_size}; expected "
            f"{expected_mode}/{expected_input_size}"
        )
    model = QNetwork(input_size=input_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return DQNPolicy(model, torch.device("cpu"))


def _validate_environment_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    if not seeds:
        raise ValueError("environment_seeds must not be empty")
    if any(
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
        for seed in seeds
    ):
        raise ValueError("environment seeds must be non-negative integers")
    normalized = tuple(int(seed) for seed in seeds)
    if len(set(normalized)) != len(normalized):
        raise ValueError("environment seeds must be unique")
    return normalized


def _episode_row(
    method: str,
    replicate_seed: int,
    training_seed: int | str,
    policy_seed: int | str,
    environment_seed: int,
    env: SnakeEnv,
    policy: ActionPolicy,
) -> dict[str, int | str]:
    episode = run_episode(env, policy, seed=environment_seed)
    return {
        "method": method,
        "replicate_seed": replicate_seed,
        "training_seed": training_seed,
        "policy_seed": policy_seed,
        "environment_seed": environment_seed,
        "score": int(episode.info["score"]),
        "food_count": int(episode.info["score"]),
        "survival_steps": int(episode.info["steps"]),
        "end_reason": str(episode.info["end_reason"]),
    }


def _summarize_rows(
    rows: Sequence[dict[str, int | str]],
) -> tuple[list[dict[str, int | float | str]], list[dict[str, int | float | str]]]:
    by_replicate: dict[tuple[str, int], list[dict[str, int | str]]] = defaultdict(list)
    for row in rows:
        by_replicate[(str(row["method"]), int(row["replicate_seed"]))].append(row)

    per_seed: list[dict[str, int | float | str]] = []
    for (method, replicate_seed), episodes in sorted(by_replicate.items()):
        scores = [int(row["score"]) for row in episodes]
        survivals = [int(row["survival_steps"]) for row in episodes]
        reason_counts = {
            reason: sum(row["end_reason"] == reason for row in episodes)
            for reason in END_REASONS
        }
        per_seed.append({
            "method": method,
            "replicate_seed": replicate_seed,
            "evaluation_games": len(episodes),
            "mean_score": statistics.fmean(scores),
            "score_population_sd_across_games": statistics.pstdev(scores),
            "mean_survival_steps": statistics.fmean(survivals),
            **{
                f"{reason}_count": reason_counts[reason]
                for reason in END_REASONS
            },
            **{
                f"{reason}_rate": reason_counts[reason] / len(episodes)
                for reason in END_REASONS
            },
        })

    by_method: dict[str, list[dict[str, int | float | str]]] = defaultdict(list)
    for row in per_seed:
        by_method[str(row["method"])].append(row)
    summaries: list[dict[str, int | float | str]] = []
    for method, replicates in sorted(by_method.items()):
        replicate_scores = [float(row["mean_score"]) for row in replicates]
        replicate_survivals = [
            float(row["mean_survival_steps"]) for row in replicates
        ]
        game_count = sum(int(row["evaluation_games"]) for row in replicates)
        reason_counts = {
            reason: sum(int(row[f"{reason}_count"]) for row in replicates)
            for reason in END_REASONS
        }
        summaries.append({
            "method": method,
            "replicates": len(replicates),
            "games": game_count,
            "mean_score_across_seeds": statistics.fmean(replicate_scores),
            "population_sd_mean_score_across_seeds": statistics.pstdev(
                replicate_scores
            ),
            "mean_survival_steps_across_seeds": statistics.fmean(
                replicate_survivals
            ),
            "population_sd_mean_survival_across_seeds": statistics.pstdev(
                replicate_survivals
            ),
            **{
                f"{reason}_count": reason_counts[reason]
                for reason in END_REASONS
            },
            **{
                f"{reason}_rate": reason_counts[reason] / game_count
                for reason in END_REASONS
            },
        })
    return per_seed, summaries


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, object]],
) -> None:
    with path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_final_evaluation(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    environment_seeds: Sequence[int] = FINAL_ENVIRONMENT_SEEDS,
    sources: Sequence[ModelSource] = MODEL_SOURCES,
    config: GameConfig | None = None,
) -> dict[str, object]:
    output_path = Path(output_dir)
    if output_path.exists():
        raise FileExistsError(f"final-test output already exists: {output_path}")
    seeds = _validate_environment_seeds(environment_seeds)
    game_config = config or GameConfig()

    loaded_models: list[tuple[ModelSource, int, Path, DQNPolicy]] = []
    for source in sources:
        for training_seed in REPLICATE_SEEDS:
            checkpoint_path = (
                source.output_dir / f"seed_{training_seed}" / "best.pt"
            )
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")
            policy = _load_checkpoint_policy(
                checkpoint_path, source.feature_mode
            )
            loaded_models.append(
                (source, training_seed, checkpoint_path, policy)
            )

    rows: list[dict[str, int | str]] = []
    for source, training_seed, _, policy in loaded_models:
        for environment_seed in seeds:
            env = SnakeEnv(game_config, feature_mode=source.feature_mode)
            rows.append(_episode_row(
                source.method,
                training_seed,
                training_seed,
                "",
                environment_seed,
                env,
                policy,
            ))

    for method, policy_factory, stream in _BASELINE_SOURCES:
        for policy_seed in REPLICATE_SEEDS:
            for episode_index, environment_seed in enumerate(seeds):
                policy_rng = np.random.default_rng(
                    np.random.SeedSequence([policy_seed, episode_index, stream])
                )
                policy = policy_factory(policy_rng)
                env = SnakeEnv(game_config)
                rows.append(_episode_row(
                    method,
                    policy_seed,
                    "",
                    policy_seed,
                    environment_seed,
                    env,
                    policy,
                ))

    per_seed_summaries, summaries = _summarize_rows(rows)
    if output_path.exists():
        raise FileExistsError(f"final-test output already exists: {output_path}")
    output_path.mkdir(parents=True)
    _write_csv(
        output_path / "per_game_results.csv",
        (
            "method",
            "replicate_seed",
            "training_seed",
            "policy_seed",
            "environment_seed",
            "score",
            "food_count",
            "survival_steps",
            "end_reason",
        ),
        rows,
    )
    _write_csv(
        output_path / "per_seed_summary.csv",
        (
            "method",
            "replicate_seed",
            "evaluation_games",
            "mean_score",
            "score_population_sd_across_games",
            "mean_survival_steps",
            "wall_count",
            "self_count",
            "timeout_count",
            "win_count",
            "wall_rate",
            "self_rate",
            "timeout_rate",
            "win_rate",
        ),
        per_seed_summaries,
    )
    _write_csv(
        output_path / "summary.csv",
        (
            "method",
            "replicates",
            "games",
            "mean_score_across_seeds",
            "population_sd_mean_score_across_seeds",
            "mean_survival_steps_across_seeds",
            "population_sd_mean_survival_across_seeds",
            "wall_count",
            "self_count",
            "timeout_count",
            "win_count",
            "wall_rate",
            "self_rate",
            "timeout_rate",
            "win_rate",
        ),
        summaries,
    )
    metadata = {
        "environment_seeds": list(seeds),
        "replicate_seeds": list(REPLICATE_SEEDS),
        "methods": [
            {"method": source.method, "output_dir": str(source.output_dir),
             "feature_mode": source.feature_mode}
            for source in sources
        ] + [
            {"method": method, "replicate_seeds": list(REPLICATE_SEEDS)}
            for method, _, _ in _BASELINE_SOURCES
        ],
        "game_config": asdict(game_config),
        "episode_step_cap": None,
        "action_selection": "greedy for trained checkpoints",
        "population_standard_deviation": "ddof=0 across replicate mean scores",
        "training_performed": False,
    }
    (output_path / "settings.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Evaluated {len(loaded_models)} checkpoints and "
        f"{len(rows) - len(loaded_models) * len(seeds)} baseline episodes "
        f"on {len(seeds)} environment seeds."
    )
    print(f"Final-test results saved to {output_path}")
    return {
        "output_dir": str(output_path),
        "checkpoint_count": len(loaded_models),
        "evaluation_episode_count": len(rows),
        "per_seed_summaries": per_seed_summaries,
        "summaries": summaries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the approved Snake checkpoints on fixed final-test seeds."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    try:
        run_final_evaluation(args.output_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
