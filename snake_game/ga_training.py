"""Genetic-algorithm training for the free-space Snake policy."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
import random
from pathlib import Path
import time
from collections.abc import Sequence

import numpy as np
import torch

from snake_game import FeatureMode, GameConfig, SnakeEnv, run_episode
from snake_game.dqn import DQNPolicy, QNetwork

TRAINING_SEEDS = (0, 1, 2, 3, 4)
EVALUATION_SEEDS = tuple(range(10_000, 10_020))
_RESERVED_SEEDS = frozenset((*EVALUATION_SEEDS, *range(20_000, 20_100)))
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
    "generation",
)
_GENERATION_FIELDS = (
    "training_seed",
    "generation",
    "training_steps",
    "generation_seconds",
    "steps_per_second",
    "mean_fitness",
    "best_fitness",
    "mean_survival_steps",
    "best_survival_steps",
    "games_hit_step_cap",
    "environment_seeds",
)
_GAME_FIELDS = (
    "training_seed",
    "generation",
    "individual",
    "game",
    "environment_seed",
    "score",
    "survival_steps",
    "end_reason",
    "hit_step_cap",
)
_SEED_FIELDS = ("training_seed", "generation", "game", "environment_seed")
_PARAMETER_SHAPES = ((64, 14), (64,), (3, 64), (3,))


@dataclass(frozen=True)
class GASettings:
    population_size: int = 50
    games_per_individual: int = 3
    mutation_rate: float = 0.01
    mutation_sd: float = 0.1
    elite_count: int = 2
    tournament_size: int = 3
    game_step_cap: int = 1_000

    def __post_init__(self) -> None:
        for name in (
            "population_size",
            "games_per_individual",
            "elite_count",
            "tournament_size",
            "game_step_cap",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.elite_count >= self.population_size:
            raise ValueError("elite_count must be less than population_size")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size cannot exceed population_size")
        if (
            isinstance(self.mutation_rate, bool)
            or not isinstance(self.mutation_rate, (int, float))
            or not math.isfinite(self.mutation_rate)
            or not 0 <= self.mutation_rate <= 1
        ):
            raise ValueError("mutation_rate must be between 0 and 1")
        if (
            isinstance(self.mutation_sd, bool)
            or not isinstance(self.mutation_sd, (int, float))
            or not math.isfinite(self.mutation_sd)
            or self.mutation_sd < 0
        ):
            raise ValueError("mutation_sd must be a finite non-negative number")


@dataclass(frozen=True)
class Fitness:
    mean_score: float
    mean_survival_steps: float


def seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("training_seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _flatten_model(model: QNetwork) -> np.ndarray:
    return np.concatenate([
        parameter.detach().cpu().numpy().reshape(-1).copy()
        for parameter in model.parameters()
    ]).astype(np.float32, copy=False)


def _load_chromosome(model: QNetwork, chromosome: np.ndarray) -> None:
    expected_size = sum(math.prod(shape) for shape in _PARAMETER_SHAPES)
    if chromosome.ndim != 1 or chromosome.size != expected_size:
        raise ValueError(f"chromosome must have {expected_size} parameters")
    offset = 0
    with torch.no_grad():
        for parameter, shape in zip(model.parameters(), _PARAMETER_SHAPES):
            size = math.prod(shape)
            values = torch.as_tensor(
                chromosome[offset:offset + size].reshape(shape),
                dtype=parameter.dtype,
                device=parameter.device,
            )
            parameter.copy_(values)
            offset += size


def _new_population(population_size: int) -> list[np.ndarray]:
    return [_flatten_model(QNetwork(input_size=14)) for _ in range(population_size)]


def _fitness_key(fitness: Fitness) -> tuple[float, float]:
    return fitness.mean_score, fitness.mean_survival_steps


def _uniform_crossover(
    first: np.ndarray,
    second: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    mask = rng.random(first.size) < 0.5
    return np.where(mask, first, second).astype(np.float32, copy=False)


def _mutate(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    mutation_rate: float,
    mutation_sd: float,
) -> np.ndarray:
    mutated = chromosome.copy()
    mask = rng.random(chromosome.size) < mutation_rate
    mutated[mask] += rng.normal(0.0, mutation_sd, size=int(mask.sum()))
    return mutated


def _tournament_select(
    evaluated: Sequence[tuple[np.ndarray, Fitness]],
    tournament_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    contestants = rng.choice(len(evaluated), size=tournament_size, replace=True)
    winner = max(
        (evaluated[int(index)] for index in contestants),
        key=lambda item: _fitness_key(item[1]),
    )
    return winner[0]


def _breed_next_generation(
    evaluated: Sequence[tuple[np.ndarray, Fitness]],
    settings: GASettings,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    ranked = sorted(evaluated, key=lambda item: _fitness_key(item[1]), reverse=True)
    next_population = [
        chromosome.copy() for chromosome, _ in ranked[:settings.elite_count]
    ]
    while len(next_population) < settings.population_size:
        first = _tournament_select(ranked, settings.tournament_size, rng)
        second = _tournament_select(ranked, settings.tournament_size, rng)
        child = _uniform_crossover(first, second, rng)
        next_population.append(
            _mutate(child, rng, settings.mutation_rate, settings.mutation_sd)
        )
    return next_population


def derive_generation_seeds(
    training_seed: int,
    generation: int,
    games_per_individual: int,
    used_seeds: set[int] | None = None,
) -> tuple[int, ...]:
    """Derive distinct, non-reserved environment seeds shared by a generation."""
    used = used_seeds if used_seeds is not None else set()
    result: list[int] = []
    for game_index in range(games_per_individual):
        stream = 0
        while True:
            sequence = np.random.SeedSequence(
                [training_seed, generation, game_index, stream]
            )
            candidate = int(sequence.generate_state(1, dtype=np.uint64)[0])
            if candidate not in _RESERVED_SEEDS and candidate not in used:
                used.add(candidate)
                result.append(candidate)
                break
            stream += 1
    return tuple(result)


def _append_rows(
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


def _run_training_game(
    chromosome: np.ndarray,
    environment_seed: int,
    config: GameConfig,
    game_step_cap: int,
    remaining_budget: int | None,
    model: QNetwork,
) -> tuple[dict[str, int | str | bool], int, bool]:
    _load_chromosome(model, chromosome)
    policy = DQNPolicy(model, torch.device("cpu"))
    env = SnakeEnv(config, feature_mode="free_space")
    state, info = env.reset(seed=environment_seed)
    episode_steps = 0
    budget_stopped = False
    while not env.ended and episode_steps < game_step_cap:
        if remaining_budget is not None and episode_steps >= remaining_budget:
            budget_stopped = True
            break
        action = policy.act(state)
        state, _, _, _, info = env.step(action)
        episode_steps += 1
    if remaining_budget is not None and episode_steps >= remaining_budget:
        if not env.ended and episode_steps < game_step_cap:
            budget_stopped = True
    hit_step_cap = (
        not env.ended and episode_steps >= game_step_cap and not budget_stopped
    )
    end_reason = (
        "step_cap" if hit_step_cap else
        "budget_stop" if budget_stopped else
        str(info["end_reason"])
    )
    return (
        {
            "environment_seed": environment_seed,
            "score": int(info["score"]),
            "survival_steps": episode_steps,
            "end_reason": end_reason,
            "hit_step_cap": hit_step_cap,
        },
        episode_steps,
        budget_stopped,
    )


def _evaluate_model(
    chromosome: np.ndarray,
    generation: int,
    training_seed: int,
    training_step: int,
    config: GameConfig,
) -> list[dict[str, int | str | float]]:
    model = QNetwork(input_size=14)
    _load_chromosome(model, chromosome)
    model.eval()
    policy = DQNPolicy(model, torch.device("cpu"))
    results: list[dict[str, int | str | float]] = []
    for environment_seed in EVALUATION_SEEDS:
        env = SnakeEnv(config, feature_mode="free_space")
        episode = run_episode(env, policy, seed=environment_seed)
        results.append({
            "training_seed": training_seed,
            "training_step": training_step,
            "environment_seed": environment_seed,
            "score": int(episode.info["score"]),
            "survival_steps": int(episode.info["steps"]),
            "end_reason": str(episode.info["end_reason"]),
            "generation": generation,
        })
    mean_score = float(np.mean([row["score"] for row in results]))
    mean_survival = float(np.mean([row["survival_steps"] for row in results]))
    end_counts = {
        reason: sum(row["end_reason"] == reason for row in results)
        for reason in ("wall", "self", "timeout", "win")
    }
    return [
        {
            **row,
            "mean_score": mean_score,
            "mean_survival_steps": mean_survival,
            "wall_count": end_counts["wall"],
            "self_count": end_counts["self"],
            "timeout_count": end_counts["timeout"],
            "win_count": end_counts["win"],
        }
        for row in results
    ]


def _save_checkpoint(
    path: Path,
    chromosome: np.ndarray,
    training_seed: int,
    training_step: int,
    generation: int,
    mean_evaluation_score: float,
) -> None:
    model = QNetwork(input_size=14)
    _load_chromosome(model, chromosome)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "training_seed": training_seed,
            "training_step": training_step,
            "generation": generation,
            "mean_evaluation_score": mean_evaluation_score,
            "feature_mode": "free_space",
            "input_size": 14,
        },
        path,
    )


def train_seed(
    training_seed: int,
    output_dir: str | Path,
    *,
    step_budget: int | None = None,
    generations: int | None = None,
    settings: GASettings | None = None,
    config: GameConfig | None = None,
) -> dict[str, object]:
    if (step_budget is None) == (generations is None):
        raise ValueError("specify exactly one of step_budget or generations")
    if step_budget is not None and (
        isinstance(step_budget, bool) or not isinstance(step_budget, int)
        or step_budget < 1
    ):
        raise ValueError("step_budget must be a positive integer")
    if generations is not None and (
        isinstance(generations, bool) or not isinstance(generations, int)
        or generations < 1
    ):
        raise ValueError("generations must be a positive integer")
    seed_everything(training_seed)
    params = settings or GASettings()
    game_config = config or GameConfig()
    root = Path(output_dir)
    output_path = root / f"seed_{training_seed}"
    output_path.mkdir(parents=True, exist_ok=True)
    generation_log = output_path / "generations.csv"
    game_log = output_path / "training_games.csv"
    seed_log = output_path / "training_seeds.csv"
    evaluation_log = output_path / "evaluation.csv"
    settings_path = output_path / "settings.json"
    output_files = (
        generation_log,
        game_log,
        seed_log,
        evaluation_log,
        settings_path,
        output_path / "best.pt",
    )
    if any(path.exists() for path in output_files):
        raise FileExistsError(f"training output already exists: {output_path}")

    ga_rng_seed = [training_seed, 1]
    rng = np.random.default_rng(np.random.SeedSequence(ga_rng_seed))
    population = _new_population(params.population_size)
    model = QNetwork(input_size=14)
    settings_data: dict[str, object] = {
        "training_seed": training_seed,
        "python_seed": training_seed,
        "numpy_legacy_seed": training_seed,
        "torch_seed": training_seed,
        "genetic_rng_seed_sequence": ga_rng_seed,
        "training_environment_seed_derivation": (
            "SeedSequence([training_seed, generation, game_index, stream]); "
            "stream increments to avoid reserved or previously used seeds"
        ),
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "reserved_training_seed_ranges": [[10_000, 10_019], [20_000, 20_099]],
        "game_config": asdict(game_config),
        "feature_mode": "free_space",
        "network": {"input_size": 14, "hidden_size": 64, "output_size": 3},
        "ga": asdict(params),
        "step_budget": step_budget,
        "generations_requested": generations,
        "evaluation_count": 20 if step_budget is not None else 1,
        "evaluation_schedule": (
            "20 evenly spaced step targets; run at completed-generation boundaries"
            if step_budget is not None else "one evaluation after the final generation"
        ),
    }
    settings_path.write_text(json.dumps(settings_data, indent=2), encoding="utf-8")

    used_seeds: set[int] = set()
    total_steps = 0
    completed_generations = 0
    generation_summaries: list[dict[str, object]] = []
    best_chromosome: np.ndarray | None = None
    best_fitness: Fitness | None = None
    best_eval_key: tuple[float, float] | None = None
    next_eval_index = 1
    evaluation_count = 20 if step_budget is not None else 1
    eval_targets = (
        [max(1, math.ceil(step_budget * index / evaluation_count))
         for index in range(1, evaluation_count + 1)]
        if step_budget is not None else []
    )
    started = time.perf_counter()
    generation_index = 0

    while (
        generations is None or generation_index < generations
    ) and (
        step_budget is None or total_steps < step_budget
    ):
        generation_started = time.perf_counter()
        generation_seeds = derive_generation_seeds(
            training_seed, generation_index, params.games_per_individual, used_seeds
        )
        _append_rows(seed_log, _SEED_FIELDS, [
            {
                "training_seed": training_seed,
                "generation": generation_index + 1,
                "game": game_index + 1,
                "environment_seed": environment_seed,
            }
            for game_index, environment_seed in enumerate(generation_seeds)
        ])
        evaluated: list[tuple[np.ndarray, Fitness]] = []
        game_rows: list[dict[str, object]] = []
        generation_steps = 0
        generation_caps = 0
        budget_stopped = False

        for individual_index, chromosome in enumerate(population):
            scores: list[int] = []
            survivals: list[int] = []
            for game_index, environment_seed in enumerate(generation_seeds):
                remaining = (
                    None if step_budget is None else step_budget - total_steps
                )
                if remaining is not None and remaining <= 0:
                    budget_stopped = True
                    break
                result, game_steps, stopped = _run_training_game(
                    chromosome,
                    environment_seed,
                    game_config,
                    params.game_step_cap,
                    remaining,
                    model,
                )
                total_steps += game_steps
                generation_steps += game_steps
                generation_caps += int(bool(result["hit_step_cap"]))
                game_rows.append({
                    "training_seed": training_seed,
                    "generation": generation_index + 1,
                    "individual": individual_index + 1,
                    "game": game_index + 1,
                    **result,
                })
                if stopped:
                    budget_stopped = True
                    break
                scores.append(int(result["score"]))
                survivals.append(int(result["survival_steps"]))
            if budget_stopped:
                break
            evaluated.append((
                chromosome,
                Fitness(
                    float(np.mean(scores)),
                    float(np.mean(survivals)),
                ),
            ))

        _append_rows(game_log, _GAME_FIELDS, game_rows)
        generation_complete = len(evaluated) == params.population_size
        if generation_complete:
            completed_generations += 1
            generation_index += 1
            ranked = sorted(
                evaluated,
                key=lambda item: _fitness_key(item[1]),
                reverse=True,
            )
            best_chromosome, best_fitness = ranked[0][0].copy(), ranked[0][1]
            generation_elapsed = time.perf_counter() - generation_started
            fitnesses = [fitness for _, fitness in evaluated]
            summary: dict[str, object] = {
                "training_seed": training_seed,
                "generation": generation_index,
                "training_steps": generation_steps,
                "generation_seconds": generation_elapsed,
                "steps_per_second": generation_steps / generation_elapsed,
                "mean_fitness": float(np.mean([f.mean_score for f in fitnesses])),
                "best_fitness": best_fitness.mean_score,
                "mean_survival_steps": float(
                    np.mean([f.mean_survival_steps for f in fitnesses])
                ),
                "best_survival_steps": best_fitness.mean_survival_steps,
                "games_hit_step_cap": generation_caps,
                "environment_seeds": json.dumps(generation_seeds),
            }
            generation_summaries.append(summary)
            _append_rows(generation_log, _GENERATION_FIELDS, [summary])
            print(
                f"seed={training_seed} generation={generation_index} "
                f"steps={generation_steps} seconds={generation_elapsed:.3f} "
                f"mean_fitness={summary['mean_fitness']:.3f} "
                f"best_fitness={summary['best_fitness']:.3f} "
                f"games_hit_1000_cap={generation_caps}"
            )

            if step_budget is not None:
                while (
                    next_eval_index <= evaluation_count
                    and eval_targets[next_eval_index - 1] <= total_steps
                ):
                    eval_rows = _evaluate_model(
                        best_chromosome,
                        generation_index,
                        training_seed,
                        total_steps,
                        game_config,
                    )
                    _append_rows(evaluation_log, _EVALUATION_FIELDS, [
                        {field: row[field] for field in _EVALUATION_FIELDS}
                        for row in eval_rows
                    ])
                    eval_key = (
                        float(eval_rows[0]["mean_score"]),
                        float(eval_rows[0]["mean_survival_steps"]),
                    )
                    if best_eval_key is None or eval_key > best_eval_key:
                        best_eval_key = eval_key
                        _save_checkpoint(
                            output_path / "best.pt",
                            best_chromosome,
                            training_seed,
                            total_steps,
                            generation_index,
                            eval_key[0],
                        )
                    next_eval_index += 1
            elif generation_index == generations:
                eval_started = time.perf_counter()
                eval_rows = _evaluate_model(
                    best_chromosome,
                    generation_index,
                    training_seed,
                    total_steps,
                    game_config,
                )
                evaluation_seconds = time.perf_counter() - eval_started
                _append_rows(evaluation_log, _EVALUATION_FIELDS, [
                    {field: row[field] for field in _EVALUATION_FIELDS}
                    for row in eval_rows
                ])
                best_eval_key = (
                    float(eval_rows[0]["mean_score"]),
                    float(eval_rows[0]["mean_survival_steps"]),
                )
                _save_checkpoint(
                    output_path / "best.pt",
                    best_chromosome,
                    training_seed,
                    total_steps,
                    generation_index,
                    best_eval_key[0],
                )
                settings_data["one_evaluation_seconds"] = evaluation_seconds
                print(
                    f"seed={training_seed} evaluation_seconds="
                    f"{evaluation_seconds:.3f} "
                    f"mean_fitness={best_eval_key[0]:.3f}"
                )

            population = _breed_next_generation(evaluated, params, rng)
        else:
            break

    if completed_generations == 0 or best_chromosome is None or best_fitness is None:
        raise RuntimeError(
            "step budget ended before a complete generation; increase --steps"
        )
    if step_budget is not None:
        while next_eval_index <= evaluation_count:
            eval_rows = _evaluate_model(
                best_chromosome,
                completed_generations,
                training_seed,
                total_steps,
                game_config,
            )
            _append_rows(evaluation_log, _EVALUATION_FIELDS, [
                {field: row[field] for field in _EVALUATION_FIELDS}
                for row in eval_rows
            ])
            eval_key = (
                float(eval_rows[0]["mean_score"]),
                float(eval_rows[0]["mean_survival_steps"]),
            )
            if best_eval_key is None or eval_key > best_eval_key:
                best_eval_key = eval_key
                _save_checkpoint(
                    output_path / "best.pt",
                    best_chromosome,
                    training_seed,
                    total_steps,
                    completed_generations,
                    eval_key[0],
                )
            next_eval_index += 1
    elapsed = time.perf_counter() - started
    settings_data["completed_generations"] = completed_generations
    settings_data["actual_training_steps"] = total_steps
    settings_data["elapsed_seconds"] = elapsed
    settings_data["steps_per_second"] = total_steps / elapsed
    settings_data["best_fitness"] = asdict(best_fitness)
    settings_data["best_evaluation"] = (
        {"mean_score": best_eval_key[0], "mean_survival_steps": best_eval_key[1]}
        if best_eval_key is not None else None
    )
    settings_path.write_text(json.dumps(settings_data, indent=2), encoding="utf-8")
    return {
        "training_seed": training_seed,
        "training_steps": total_steps,
        "completed_generations": completed_generations,
        "elapsed_seconds": elapsed,
        "steps_per_second": total_steps / elapsed,
        "best_fitness": asdict(best_fitness),
        "generation_summaries": generation_summaries,
        "one_evaluation_seconds": settings_data.get("one_evaluation_seconds"),
        "output_dir": str(output_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a free-space Snake policy with a genetic algorithm."
    )
    budget_group = parser.add_mutually_exclusive_group(required=True)
    budget_group.add_argument("--steps", type=int, help="training-step budget per seed")
    budget_group.add_argument(
        "--generations",
        type=int,
        help="run a fixed number of generations (for calibration trials)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRAINING_SEEDS))
    parser.add_argument("--population-size", type=int, default=50)
    parser.add_argument("--games-per-individual", type=int, default=3)
    parser.add_argument("--mutation-rate", type=float, default=0.01)
    parser.add_argument("--mutation-sd", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ga_free_space"))
    args = parser.parse_args(argv)
    try:
        settings = GASettings(
            population_size=args.population_size,
            games_per_individual=args.games_per_individual,
            mutation_rate=args.mutation_rate,
            mutation_sd=args.mutation_sd,
        )
        if args.steps is not None and args.steps < 1:
            raise ValueError("--steps must be positive")
        if args.generations is not None and args.generations < 1:
            raise ValueError("--generations must be positive")
        if not args.seeds or any(seed < 0 for seed in args.seeds):
            raise ValueError("--seeds must contain non-negative integers")
        for seed in args.seeds:
            train_seed(
                seed,
                args.output_dir,
                step_budget=args.steps,
                generations=args.generations,
                settings=settings,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
