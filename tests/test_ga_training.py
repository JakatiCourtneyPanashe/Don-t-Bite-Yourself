import csv
import json

import numpy as np
import pytest
import torch

import snake_game.ga_training as ga
from snake_game.dqn import QNetwork


def test_qnetwork_initialization_and_chromosome_round_trip() -> None:
    torch.manual_seed(37)
    expected = QNetwork(input_size=14)
    torch.manual_seed(37)
    chromosome = ga._flatten_model(QNetwork(input_size=14))

    actual = QNetwork(input_size=14)
    ga._load_chromosome(actual, chromosome)
    inputs = torch.arange(28, dtype=torch.float32).reshape(2, 14)

    assert torch.equal(actual(inputs), expected(inputs))


def test_genetic_operators_use_uniform_alleles_mutation_and_elitism() -> None:
    rng = np.random.default_rng(19)
    first = np.zeros(128, dtype=np.float32)
    second = np.ones(128, dtype=np.float32)
    child = ga._uniform_crossover(first, second, rng)
    assert set(np.unique(child)) == {0.0, 1.0}

    mutated = ga._mutate(first, rng, mutation_rate=1.0, mutation_sd=0.25)
    assert np.any(mutated != first)

    evaluated = [
        (first, ga.Fitness(1.0, 10.0)),
        (second, ga.Fitness(2.0, 20.0)),
        (np.full(128, 3.0, dtype=np.float32), ga.Fitness(2.0, 30.0)),
    ]
    settings = ga.GASettings(
        population_size=4,
        games_per_individual=1,
        elite_count=2,
        tournament_size=2,
        mutation_rate=0.0,
    )
    next_population = ga._breed_next_generation(evaluated, settings, rng)

    assert np.array_equal(next_population[0], evaluated[2][0])
    assert np.array_equal(next_population[1], evaluated[1][0])


def test_fitness_uses_survival_only_after_score_tie() -> None:
    better_score = ga.Fitness(2.0, 1.0)
    longer_survival = ga.Fitness(1.0, 1_000.0)
    same_score_longer = ga.Fitness(2.0, 100.0)

    assert ga._fitness_key(better_score) > ga._fitness_key(longer_survival)
    assert ga._fitness_key(same_score_longer) > ga._fitness_key(better_score)


def test_tournament_selection_returns_best_contestant() -> None:
    evaluated = [
        (np.zeros(1, dtype=np.float32), ga.Fitness(1.0, 100.0)),
        (np.ones(1, dtype=np.float32), ga.Fitness(2.0, 10.0)),
        (np.full(1, 3.0, dtype=np.float32), ga.Fitness(3.0, 1.0)),
    ]

    winner = ga._tournament_select(
        evaluated, tournament_size=3, rng=np.random.default_rng(7)
    )

    assert np.array_equal(winner, evaluated[2][0])


def test_generation_seeds_are_repeatable_unique_and_avoid_reserved_ranges() -> None:
    used: set[int] = set()
    first = ga.derive_generation_seeds(0, 0, 3, used)
    next_generation = ga.derive_generation_seeds(0, 1, 3, used)

    assert first == ga.derive_generation_seeds(0, 0, 3)
    assert len(set(first + next_generation)) == 6
    assert not any(10_000 <= seed <= 10_019 for seed in first + next_generation)
    assert not any(20_000 <= seed <= 20_099 for seed in first + next_generation)


class _NeverEndingEnv:
    def __init__(self, config, feature_mode="free_space") -> None:
        del config, feature_mode
        self.ended = False
        self.steps = 0

    def reset(self, seed=None):
        del seed
        self.steps = 0
        return np.zeros(14, dtype=np.float32), {
            "score": 0, "steps": 0, "end_reason": "none"
        }

    def step(self, action):
        del action
        self.steps += 1
        return np.zeros(14, dtype=np.float32), 0.0, False, False, {
            "score": 0, "steps": self.steps, "end_reason": "none"
        }


def test_training_game_cap_is_training_only(monkeypatch) -> None:
    monkeypatch.setattr(ga, "SnakeEnv", _NeverEndingEnv)
    model = QNetwork(input_size=14)
    result, steps, stopped = ga._run_training_game(
        ga._flatten_model(model),
        123,
        ga.GameConfig(),
        game_step_cap=1_000,
        remaining_budget=None,
        model=model,
    )

    assert steps == 1_000
    assert result["hit_step_cap"] is True
    assert result["end_reason"] == "step_cap"
    assert stopped is False


def test_environment_timeout_is_not_replaced_by_training_cap(monkeypatch) -> None:
    class TimeoutEnv(_NeverEndingEnv):
        def step(self, action):
            del action
            self.steps += 1
            self.ended = True
            return np.zeros(14, dtype=np.float32), 0.0, False, True, {
                "score": 0, "steps": self.steps, "end_reason": "timeout"
            }

    monkeypatch.setattr(ga, "SnakeEnv", TimeoutEnv)
    model = QNetwork(input_size=14)
    result, steps, stopped = ga._run_training_game(
        ga._flatten_model(model),
        123,
        ga.GameConfig(),
        game_step_cap=1_000,
        remaining_budget=None,
        model=model,
    )

    assert steps == 1
    assert result["end_reason"] == "timeout"
    assert result["hit_step_cap"] is False
    assert stopped is False


def test_short_training_writes_qnetwork_checkpoint_and_dqn_evaluation_schema(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(ga, "EVALUATION_SEEDS", (10_000, 10_001))
    settings = ga.GASettings(
        population_size=2,
        games_per_individual=1,
        elite_count=1,
        tournament_size=1,
        game_step_cap=2,
    )

    result = ga.train_seed(
        0,
        tmp_path,
        generations=1,
        settings=settings,
        config=ga.GameConfig(width=3, height=2),
    )
    output = tmp_path / "seed_0"
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model = QNetwork(input_size=14)
    model.load_state_dict(checkpoint["model_state_dict"])
    with (output / "evaluation.csv").open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    settings_data = json.loads((output / "settings.json").read_text(encoding="utf-8"))

    assert result["completed_generations"] == 1
    assert checkpoint["input_size"] == 14
    assert checkpoint["feature_mode"] == "free_space"
    assert rows[0]["environment_seed"] == "10000"
    assert rows[0]["generation"] == "1"
    assert set(rows[0]) == set(ga._EVALUATION_FIELDS)
    assert settings_data["evaluation_count"] == 1
    assert settings_data["training_seed"] == 0


def test_step_budget_stops_exactly_and_writes_twenty_evaluations(
    tmp_path, monkeypatch
) -> None:
    class TwoStepEnv(_NeverEndingEnv):
        def step(self, action):
            del action
            self.steps += 1
            self.ended = self.steps >= 2
            return np.zeros(14, dtype=np.float32), 0.0, self.ended, False, {
                "score": 0, "steps": self.steps,
                "end_reason": "wall" if self.ended else "none",
            }

    monkeypatch.setattr(ga, "SnakeEnv", TwoStepEnv)
    monkeypatch.setattr(ga, "EVALUATION_SEEDS", (10_000,))
    settings = ga.GASettings(
        population_size=2,
        games_per_individual=1,
        elite_count=1,
        tournament_size=1,
        game_step_cap=10,
    )
    result = ga.train_seed(
        2,
        tmp_path,
        step_budget=7,
        settings=settings,
        config=ga.GameConfig(width=3, height=2),
    )
    output = tmp_path / "seed_2"
    with (output / "evaluation.csv").open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert result["training_steps"] == 7
    assert len(rows) == 20
    assert all(row["environment_seed"] == "10000" for row in rows)


def test_settings_reject_invalid_operator_values() -> None:
    with pytest.raises(ValueError, match="mutation_rate"):
        ga.GASettings(mutation_rate=1.1)
    with pytest.raises(ValueError, match="population_size"):
        ga.GASettings(population_size=0)
