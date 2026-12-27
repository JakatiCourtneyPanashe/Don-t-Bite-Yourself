import csv

import numpy as np
import pytest
import torch

from snake_game import GameConfig
from snake_game.dqn import QNetwork
from snake_game.final_test import (
    ModelSource,
    _load_checkpoint_policy,
    _summarize_rows,
    run_final_evaluation,
)


def _write_test_checkpoints(tmp_path) -> tuple[ModelSource, ...]:
    sources = []
    for source_index, feature_mode in enumerate(
        ("basic", "free_space", "free_space", "free_space", "free_space")
    ):
        root = tmp_path / f"model_{source_index}"
        sources.append(ModelSource(f"model_{source_index}", root, feature_mode))
        input_size = 11 if feature_mode == "basic" else 14
        for training_seed in range(5):
            seed_dir = root / f"seed_{training_seed}"
            seed_dir.mkdir(parents=True)
            model = QNetwork(input_size=input_size)
            torch.save({
                "model_state_dict": model.state_dict(),
                "training_seed": training_seed,
                "feature_mode": feature_mode,
                "input_size": input_size,
            }, seed_dir / "best.pt")
    return tuple(sources)


def test_loader_accepts_a_saved_qnetwork_state_dict(tmp_path) -> None:
    model = QNetwork(input_size=14)
    checkpoint = tmp_path / "best.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_mode": "free_space",
        "input_size": 14,
    }, checkpoint)

    policy = _load_checkpoint_policy(checkpoint, "free_space")

    assert policy.model.input_size == 14
    assert not policy.model.training


def test_final_evaluation_writes_rows_for_models_and_seeded_baselines(
    tmp_path,
) -> None:
    sources = _write_test_checkpoints(tmp_path)
    output = tmp_path / "final-test-smoke"

    result = run_final_evaluation(
        output,
        environment_seeds=(30_000,),
        sources=sources,
        config=GameConfig(width=3, height=2),
    )

    with (output / "per_game_results.csv").open(
        newline="", encoding="utf-8"
    ) as csv_file:
        game_rows = list(csv.DictReader(csv_file))
    with (output / "per_seed_summary.csv").open(
        newline="", encoding="utf-8"
    ) as csv_file:
        per_seed_rows = list(csv.DictReader(csv_file))
    with (output / "summary.csv").open(
        newline="", encoding="utf-8"
    ) as csv_file:
        summary_rows = list(csv.DictReader(csv_file))

    assert result["checkpoint_count"] == 25
    assert result["evaluation_episode_count"] == 35
    assert len(game_rows) == 35
    assert len(per_seed_rows) == 35
    assert len(summary_rows) == 7
    assert {row["environment_seed"] for row in game_rows} == {"30000"}
    assert all(
        not 20_000 <= int(row["environment_seed"]) <= 20_099
        for row in game_rows
    )
    assert {row["method"] for row in summary_rows} == {
        *(f"model_{index}" for index in range(5)),
        "random",
        "safe-random",
    }

    with pytest.raises(FileExistsError, match="already exists"):
        run_final_evaluation(
            output,
            environment_seeds=(30_000,),
            sources=sources,
            config=GameConfig(width=3, height=2),
        )


def test_summary_uses_population_standard_deviation_across_replicates() -> None:
    rows = [
        {
            "method": "test",
            "replicate_seed": 0,
            "score": 1,
            "survival_steps": 10,
            "end_reason": "wall",
        },
        {
            "method": "test",
            "replicate_seed": 1,
            "score": 3,
            "survival_steps": 20,
            "end_reason": "self",
        },
    ]

    per_seed, summaries = _summarize_rows(rows)

    assert [row["mean_score"] for row in per_seed] == [1.0, 3.0]
    assert summaries[0]["mean_score_across_seeds"] == 2.0
    assert summaries[0]["population_sd_mean_score_across_seeds"] == 1.0
    assert summaries[0]["mean_survival_steps_across_seeds"] == 15.0
    assert summaries[0]["wall_count"] == 1
    assert summaries[0]["self_count"] == 1


def test_checkpoint_loader_rejects_wrong_feature_mode(tmp_path) -> None:
    model = QNetwork(input_size=11)
    checkpoint = tmp_path / "bad.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_mode": "basic",
        "input_size": 11,
    }, checkpoint)

    with pytest.raises(ValueError, match="mode/size mismatch"):
        _load_checkpoint_policy(checkpoint, "free_space")
