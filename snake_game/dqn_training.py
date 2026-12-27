"""DQN training, fixed-seed evaluation, and baseline comparison."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
import random
from pathlib import Path
import time
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from torch import nn

from snake_game import FeatureMode, GameConfig, SnakeEnv, run_episode
from snake_game.dqn import DQNPolicy, QNetwork, compute_td_targets, epsilon_by_step
from snake_game.replay_buffer import ReplayBuffer
from snake_game.runner import _derived_seed, run_agent_experiment, run_experiment

TRAINING_SEEDS = (0, 1, 2, 3, 4)
EVALUATION_SEEDS = tuple(range(10_000, 10_020))
FINAL_TEST_SEEDS = tuple(range(20_000, 20_100))
_RESERVED_SEEDS = frozenset(EVALUATION_SEEDS + FINAL_TEST_SEEDS)
_EVALUATION_FIELDS = (
    "training_seed",
    "training_step",
    "environment_seed",
    "score",
    "survival_steps",
    "end_reason",
    "mean_score",
    "mean_survival_steps",
    "wall_count",
    "self_count",
    "timeout_count",
    "win_count",
)
_TRAINING_EPISODE_FIELDS = (
    "training_seed",
    "episode_index",
    "environment_seed",
    "score",
    "survival_steps",
    "end_reason",
)
_TRAINING_SEED_FIELDS = (
    "training_seed",
    "episode_index",
    "environment_seed",
)


@dataclass(frozen=True)
class DQNSettings:
    optimizer: Literal["adam", "sgd"] = "adam"
    input_size: int = 11
    hidden_size: int = 64
    output_size: int = 3
    replay_capacity: int = 50_000
    batch_size: int = 64
    learning_starts: int = 1_000
    learning_rate: float = 0.001
    gamma: float = 0.95
    target_update_steps: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50_000
    total_steps: int = 200_000
    evaluation_interval: int = 10_000

    def __post_init__(self) -> None:
        if self.optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be adam or sgd")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a finite positive number")


def seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _create_optimizer(
    model: QNetwork,
    optimizer_name: Literal["adam", "sgd"],
    learning_rate: float,
) -> torch.optim.Optimizer:
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=learning_rate, momentum=0.0
        )
    raise ValueError("optimizer must be adam or sgd")


def derive_training_environment_seed(training_seed: int, episode_index: int) -> int:
    """Use the runner's SeedSequence method, excluding reserved evaluation seeds."""
    if isinstance(episode_index, bool) or not isinstance(episode_index, int):
        raise ValueError("episode_index must be a non-negative integer")
    if episode_index < 0:
        raise ValueError("episode_index must be a non-negative integer")
    stream = 0
    while True:
        environment_seed = _derived_seed(training_seed, episode_index, stream)
        if environment_seed not in _RESERVED_SEEDS:
            return environment_seed
        stream += 1


def evaluate_model(
    model: QNetwork,
    seeds: Sequence[int],
    config: GameConfig,
    device: torch.device,
    feature_mode: FeatureMode = "basic",
) -> list[dict[str, int | str]]:
    policy = DQNPolicy(model, device)
    results: list[dict[str, int | str]] = []
    for seed in seeds:
        env = SnakeEnv(config, feature_mode=feature_mode)
        episode = run_episode(env, policy, seed=int(seed))
        results.append({
            "environment_seed": int(seed),
            "score": int(episode.info["score"]),
            "survival_steps": int(episode.info["steps"]),
            "end_reason": str(episode.info["end_reason"]),
        })
    return results


def _append_csv_rows(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, object]],
) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _record_evaluation(
    rows: Sequence[dict[str, int | str]],
    training_seed: int,
    training_step: int,
) -> tuple[float, list[dict[str, object]]]:
    mean_score = float(np.mean([int(row["score"]) for row in rows]))
    mean_survival = float(np.mean([int(row["survival_steps"]) for row in rows]))
    end_counts = {
        reason: sum(row["end_reason"] == reason for row in rows)
        for reason in ("wall", "self", "timeout", "win")
    }
    return mean_score, [
        {
            "training_seed": training_seed,
            "training_step": training_step,
            **row,
            "mean_score": mean_score,
            "mean_survival_steps": mean_survival,
            "wall_count": end_counts["wall"],
            "self_count": end_counts["self"],
            "timeout_count": end_counts["timeout"],
            "win_count": end_counts["win"],
        }
        for row in rows
    ]


def _save_checkpoint(
    path: Path,
    model: QNetwork,
    training_seed: int,
    training_step: int,
    mean_evaluation_score: float,
    feature_mode: FeatureMode,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "training_seed": training_seed,
            "training_step": training_step,
            "mean_evaluation_score": mean_evaluation_score,
            "feature_mode": feature_mode,
            "input_size": model.input_size,
        },
        path,
    )


def train_seed(
    training_seed: int,
    steps: int,
    output_dir: str | Path,
    config: GameConfig | None = None,
    device: str = "cpu",
    settings: DQNSettings | None = None,
    feature_mode: FeatureMode = "basic",
) -> dict[str, object]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    seed_everything(training_seed)
    game_config = config or GameConfig()
    if feature_mode not in ("basic", "free_space"):
        raise ValueError("feature_mode must be basic or free_space")
    input_size = 14 if feature_mode == "free_space" else 11
    params = settings or DQNSettings(input_size=input_size, total_steps=steps)
    if params.input_size != input_size:
        raise ValueError("DQN input_size must match the selected feature_mode")
    selected_device = torch.device(device)
    rng = np.random.default_rng(np.random.SeedSequence([training_seed, 1]))
    replay_rng = np.random.default_rng(np.random.SeedSequence([training_seed, 2]))
    replay = ReplayBuffer(params.replay_capacity, state_size=params.input_size)
    model = QNetwork(params.input_size).to(selected_device)
    target_model = QNetwork(params.input_size).to(selected_device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    optimizer = _create_optimizer(
        model, params.optimizer, params.learning_rate
    )
    loss_function = nn.SmoothL1Loss()
    output_path = Path(output_dir) / f"seed_{training_seed}"
    output_path.mkdir(parents=True, exist_ok=True)
    episode_log = output_path / "training_episodes.csv"
    seed_log = output_path / "training_seeds.csv"
    evaluation_log = output_path / "evaluation.csv"
    for path in (episode_log, seed_log, evaluation_log):
        if path.exists():
            raise FileExistsError(f"training output already exists: {path}")

    settings_data: dict[str, object] = {
        "training_seed": training_seed,
        "feature_mode": feature_mode,
        "python_seed": training_seed,
        "numpy_seed": training_seed,
        "torch_seed": training_seed,
        "action_rng_seed": [training_seed, 1],
        "replay_rng_seed": [training_seed, 2],
        "training_environment_seed_derivation": (
            "SeedSequence([training_seed, episode_index, stream]); "
            "stream increments only to avoid reserved evaluation/final seeds"
        ),
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "final_test_seeds": list(FINAL_TEST_SEEDS),
        "device": device,
        "game_config": asdict(game_config),
        "dqn": asdict(params),
        "requested_training_steps": steps,
    }
    settings_path = output_path / "settings.json"
    settings_path.write_text(json.dumps(settings_data, indent=2), encoding="utf-8")

    env = SnakeEnv(game_config, feature_mode=feature_mode)
    episode_index = 0
    environment_seed = derive_training_environment_seed(training_seed, episode_index)
    _append_csv_rows(
        seed_log,
        _TRAINING_SEED_FIELDS,
        [{
            "training_seed": training_seed,
            "episode_index": episode_index,
            "environment_seed": environment_seed,
        }],
    )
    state, _ = env.reset(seed=environment_seed)
    episode_step_count = 0
    best_mean_score = float("-inf")
    latest_mean_score: float | None = None
    last_evaluation_step = 0
    started = time.perf_counter()
    losses: list[float] = []

    for step in range(1, steps + 1):
        epsilon = epsilon_by_step(
            step,
            params.epsilon_start,
            params.epsilon_end,
            params.epsilon_decay_steps,
        )
        if rng.random() < epsilon:
            action = int(rng.integers(0, 3))
        else:
            state_tensor = torch.as_tensor(
                np.asarray(state, dtype=np.float32),
                dtype=torch.float32,
                device=selected_device,
            ).unsqueeze(0)
            with torch.no_grad():
                action = int(model(state_tensor).argmax(dim=1).item())

        next_state, reward, terminated, truncated, info = env.step(action)
        replay.add(
            state,
            action,
            reward,
            next_state,
            terminal=terminated,
        )
        episode_step_count += 1

        if step > params.learning_starts and len(replay) >= params.batch_size:
            batch = replay.sample(params.batch_size, replay_rng)
            states = torch.as_tensor(
                batch.states, dtype=torch.float32, device=selected_device
            )
            actions = torch.as_tensor(
                batch.actions, dtype=torch.long, device=selected_device
            ).unsqueeze(1)
            rewards = torch.as_tensor(
                batch.rewards, dtype=torch.float32, device=selected_device
            )
            next_states = torch.as_tensor(
                batch.next_states, dtype=torch.float32, device=selected_device
            )
            terminals = torch.as_tensor(
                batch.terminals, dtype=torch.bool, device=selected_device
            )

            predicted_q = model(states).gather(1, actions).squeeze(1)
            with torch.no_grad():
                next_q_values = target_model(next_states)
                targets = compute_td_targets(
                    rewards, next_q_values, terminals, params.gamma
                )
            loss = loss_function(predicted_q, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        if step % params.target_update_steps == 0:
            target_model.load_state_dict(model.state_dict())

        if terminated or truncated:
            _append_csv_rows(
                episode_log,
                _TRAINING_EPISODE_FIELDS,
                [{
                    "training_seed": training_seed,
                    "episode_index": episode_index,
                    "environment_seed": environment_seed,
                    "score": int(info["score"]),
                    "survival_steps": episode_step_count,
                    "end_reason": str(info["end_reason"]),
                }],
            )
            episode_index += 1
            episode_step_count = 0
            environment_seed = derive_training_environment_seed(
                training_seed, episode_index
            )
            _append_csv_rows(
                seed_log,
                _TRAINING_SEED_FIELDS,
                [{
                    "training_seed": training_seed,
                    "episode_index": episode_index,
                    "environment_seed": environment_seed,
                }],
            )
            state, _ = env.reset(seed=environment_seed)
        else:
            state = next_state

        if step % params.evaluation_interval == 0 or step == steps:
            results = evaluate_model(
                model,
                EVALUATION_SEEDS,
                game_config,
                selected_device,
                feature_mode,
            )
            latest_mean_score, rows = _record_evaluation(
                results, training_seed, step
            )
            _append_csv_rows(evaluation_log, _EVALUATION_FIELDS, rows)
            _save_checkpoint(
                output_path / "latest.pt",
                model,
                training_seed,
                step,
                latest_mean_score,
                feature_mode,
            )
            if latest_mean_score > best_mean_score:
                best_mean_score = latest_mean_score
                _save_checkpoint(
                    output_path / "best.pt",
                    model,
                    training_seed,
                    step,
                    best_mean_score,
                    feature_mode,
                )
            last_evaluation_step = step
            print(
                f"seed={training_seed} step={step} "
                f"mean_eval_score={latest_mean_score:.3f} "
                f"mean_survival_steps="
                f"{float(np.mean([row['survival_steps'] for row in results])):.3f}"
            )

    elapsed = time.perf_counter() - started
    settings_data["best_mean_evaluation_score"] = best_mean_score
    settings_data["latest_mean_evaluation_score"] = latest_mean_score
    settings_data["last_evaluation_step"] = last_evaluation_step
    settings_data["elapsed_seconds"] = elapsed
    settings_path.write_text(json.dumps(settings_data, indent=2), encoding="utf-8")
    result = {
        "training_seed": training_seed,
        "steps": steps,
        "elapsed_seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "updates": len(losses),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "best_mean_evaluation_score": best_mean_score,
        "output_dir": str(output_path),
    }
    print(
        f"seed={training_seed} complete steps={steps} "
        f"elapsed_seconds={elapsed:.3f} "
        f"steps_per_second={result['steps_per_second']:.2f} "
        f"updates={len(losses)} mean_loss={result['mean_loss']:.6f}"
    )
    return result


def run_final_tests(
    output_dir: str | Path,
    training_seeds: Sequence[int] = TRAINING_SEEDS,
    config: GameConfig | None = None,
    device: str = "cpu",
) -> list[dict[str, object]]:
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    game_config = config or GameConfig()
    results: list[dict[str, object]] = []
    root = Path(output_dir)
    for seed in training_seeds:
        checkpoint_path = root / f"seed_{seed}" / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        saved_mode = checkpoint.get("feature_mode", "basic")
        if saved_mode not in ("basic", "free_space"):
            raise ValueError(f"unsupported feature mode in {checkpoint_path}")
        feature_mode: FeatureMode = saved_mode
        input_size = int(checkpoint.get("input_size", 11))
        model = QNetwork(input_size).to(torch.device(device))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        output_path = root / f"final_dqn_seed_{seed}.csv"

        def make_policy(rng: np.random.Generator) -> DQNPolicy:
            del rng
            return DQNPolicy(model, torch.device(device))

        results.extend(
            run_agent_experiment(
                f"dqn-seed-{seed}",
                make_policy,
                len(FINAL_TEST_SEEDS),
                seed,
                game_config,
                output_path,
                environment_seeds=FINAL_TEST_SEEDS,
                feature_mode=feature_mode,
            )
        )
    for policy_name in ("random", "safe-random"):
        results.extend(
            run_experiment(
                policy_name,
                len(FINAL_TEST_SEEDS),
                0,
                game_config,
                root / f"final_{policy_name}.csv",
                environment_seeds=FINAL_TEST_SEEDS,
            )
        )
    return results


def benchmark_update_speed(
    device: str,
    batches: int = 500,
    warmup_batches: int = 50,
    input_size: int = 11,
) -> dict[str, float | str]:
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    selected_device = torch.device(device)
    torch.manual_seed(0)
    model = QNetwork(input_size).to(selected_device)
    target = QNetwork(input_size).to(selected_device)
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    states = torch.zeros((64, input_size), dtype=torch.float32, device=selected_device)
    actions = torch.zeros((64, 1), dtype=torch.long, device=selected_device)
    rewards = torch.zeros(64, dtype=torch.float32, device=selected_device)
    terminals = torch.zeros(64, dtype=torch.bool, device=selected_device)
    loss_function = nn.SmoothL1Loss()
    total = batches + warmup_batches
    started = time.perf_counter()
    for index in range(total):
        predicted = model(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            targets = compute_td_targets(
                rewards, target(states), terminals, gamma=0.95
            )
        loss = loss_function(predicted, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        if index + 1 == warmup_batches:
            started = time.perf_counter()
    elapsed = time.perf_counter() - started
    return {
        "device": device,
        "batches": float(batches),
        "elapsed_seconds": elapsed,
        "updates_per_second": batches / elapsed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate a Snake DQN.")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRAINING_SEEDS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--feature-mode", choices=("basic", "free_space"), default="basic"
    )
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--compare-speed", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.steps < 1:
            raise ValueError("steps must be positive")
        output_dir = args.output_dir or Path(
            "results/dqn_free_space"
            if args.feature_mode == "free_space"
            else "results/dqn"
        )
        input_size = 14 if args.feature_mode == "free_space" else 11
        if args.compare_speed:
            for candidate in ("cpu", "cuda"):
                if candidate == "cuda" and not torch.cuda.is_available():
                    print("CUDA speed comparison unavailable: CUDA is not available")
                    continue
                measurement = benchmark_update_speed(
                    candidate, input_size=input_size
                )
                print(
                    f"{candidate} update speed: "
                    f"{measurement['updates_per_second']:.2f} batches/second "
                    f"({measurement['elapsed_seconds']:.3f}s)"
                )
        if args.final_test:
            run_final_tests(output_dir, args.seeds, device=args.device)
        else:
            settings = DQNSettings(
                input_size=input_size,
                total_steps=args.steps,
                optimizer=args.optimizer,
                learning_rate=args.learning_rate,
            )
            for seed in args.seeds:
                train_seed(
                    seed,
                    args.steps,
                    output_dir,
                    device=args.device,
                    settings=settings,
                    feature_mode=args.feature_mode,
                )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
