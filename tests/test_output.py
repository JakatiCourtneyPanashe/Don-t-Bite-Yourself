import csv
import json

import numpy as np
import pytest

from snake_game import GameConfig
from snake_game.policies import RandomPolicy
from snake_game import runner


def _reproducible_fields(record: dict[str, object]) -> tuple[object, ...]:
    return (
        record["episode_index"],
        record["environment_seed"],
        record["policy_seed"],
        record["score"],
        record["food_count"],
        record["episode_return"],
        record["survival_steps"],
        record["final_length"],
        record["end_reason"],
        record["no_safe_action_steps"],
        record["action_log"],
    )


@pytest.mark.parametrize("policy", ["random", "safe-random"])
def test_run_writes_one_csv_row_per_episode_with_replay_data(
    tmp_path, policy: str
) -> None:
    output = tmp_path / "run.csv"
    records = runner.run_experiment(policy, 3, 17, GameConfig(), output)

    with output.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 3
    assert rows[0]["run_id"] == "run"
    assert rows[0]["policy"] == policy
    assert json.loads(rows[0]["config_json"]) == {
        "death_reward": -10.0,
        "food_reward": 10.0,
        "height": 20,
        "step_reward": 0.0,
        "width": 20,
    }
    assert isinstance(json.loads(rows[0]["action_log"]), list)
    assert records[0]["action_log"] == rows[0]["action_log"]


def test_same_seed_reproduces_episodes_and_shares_environment_seeds(tmp_path) -> None:
    first = runner.run_experiment("random", 4, 101, GameConfig(), tmp_path / "a.csv")
    repeated = runner.run_experiment(
        "random", 4, 101, GameConfig(), tmp_path / "b.csv"
    )
    safe = runner.run_experiment(
        "safe-random", 4, 101, GameConfig(), tmp_path / "c.csv"
    )

    assert [_reproducible_fields(row) for row in first] == [
        _reproducible_fields(row) for row in repeated
    ]
    assert [row["environment_seed"] for row in first] == [
        row["environment_seed"] for row in safe
    ]
    assert [row["policy_seed"] for row in first] != [
        row["policy_seed"] for row in safe
    ]


def test_no_safe_action_is_logged_and_collision_is_recorded(tmp_path, monkeypatch) -> None:
    def reset_to_trapped_state(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return self.set_state([(0, 0), (1, 0), (2, 0)], "left", (3, 0))

    monkeypatch.setattr(runner.SnakeEnv, "reset", reset_to_trapped_state)

    record = runner.run_experiment(
        "safe-random",
        1,
        0,
        GameConfig(width=4, height=1),
        tmp_path / "stuck.csv",
    )[0]

    assert record["end_reason"] == "wall"
    assert record["episode_return"] == -10
    assert record["survival_steps"] == 1
    assert len(json.loads(record["action_log"])) == 1
    assert json.loads(record["no_safe_action_steps"]) == [0]
    summary = runner.summarize([record])
    assert summary["wall_count"] == 1
    assert summary["no_safe_action_decisions"] == 1


def test_summary_statistics_use_population_standard_deviation() -> None:
    records = [
        {
            "score": 1,
            "food_count": 1,
            "episode_return": 0,
            "survival_steps": 10,
            "no_safe_action_steps": "[]",
            "end_reason": "wall",
        },
        {
            "score": 3,
            "food_count": 3,
            "episode_return": 10,
            "survival_steps": 20,
            "no_safe_action_steps": "[]",
            "end_reason": "self",
        },
    ]

    summary = runner.summarize(records)

    assert summary["episode_count"] == 2
    assert summary["mean_score"] == 2
    assert summary["score_population_stddev"] == 1
    assert summary["best_score"] == 3
    assert summary["mean_episode_return"] == 5
    assert summary["mean_survival_steps"] == 15
    assert summary["wall_count"] == 1
    assert summary["self_rate"] == 0.5


def test_runner_refuses_to_overwrite_and_invalid_parameters(tmp_path) -> None:
    output = tmp_path / "run.csv"
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        runner.run_experiment("random", 1, 0, GameConfig(), output)
    with pytest.raises(ValueError, match="episodes"):
        runner.run_experiment("random", 0, 0, GameConfig(), tmp_path / "x.csv")
    with pytest.raises(ValueError, match="seed"):
        runner.run_experiment("random", 1, -1, GameConfig(), tmp_path / "x.csv")


def test_seed_derivation_is_deterministic_and_stream_specific() -> None:
    assert runner._derived_seed(5, 2, 0) == runner._derived_seed(5, 2, 0)
    assert runner._derived_seed(5, 2, 0) != runner._derived_seed(5, 2, 1)


def test_injected_agent_uses_same_csv_schema_and_paired_environment_seeds(
    tmp_path,
) -> None:
    config = GameConfig(width=3, height=2)
    baseline = runner.run_experiment(
        "random",
        2,
        23,
        config,
        tmp_path / "baseline.csv",
    )
    first = runner.run_agent_experiment(
        "test-agent",
        RandomPolicy,
        2,
        23,
        config,
        tmp_path / "agent.csv",
    )
    second_path = tmp_path / "agent-second.csv"
    second = runner.run_agent_experiment(
        "test-agent",
        RandomPolicy,
        2,
        23,
        config,
        second_path,
    )

    assert all(record["policy"] == "test-agent" for record in first)
    assert [row["environment_seed"] for row in baseline] == [
        row["environment_seed"] for row in first
    ]
    assert [row["environment_seed"] for row in first] == [
        row["environment_seed"] for row in second
    ]
    assert all("episode_return" in row for row in first)
    with second_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 2
    assert rows[0]["policy"] == "test-agent"


def test_experiments_accept_explicit_environment_seeds(tmp_path) -> None:
    fixed_seeds = (10_000, 10_001, 10_002)
    baselines = runner.run_experiment(
        "random",
        len(fixed_seeds),
        0,
        GameConfig(width=3, height=2),
        tmp_path / "fixed-baseline.csv",
        environment_seeds=fixed_seeds,
    )
    agent = runner.run_agent_experiment(
        "fixed-agent",
        RandomPolicy,
        len(fixed_seeds),
        0,
        GameConfig(width=3, height=2),
        tmp_path / "fixed-agent.csv",
        environment_seeds=fixed_seeds,
    )

    assert [row["environment_seed"] for row in baselines] == list(fixed_seeds)
    assert [row["environment_seed"] for row in agent] == list(fixed_seeds)


def test_explicit_environment_seed_list_must_match_episode_count(tmp_path) -> None:
    with pytest.raises(ValueError, match="one seed per episode"):
        runner.run_experiment(
            "random",
            2,
            0,
            GameConfig(),
            tmp_path / "bad-seeds.csv",
            environment_seeds=(100,),
        )


def test_injected_agent_can_evaluate_with_free_space_observations(tmp_path) -> None:
    observed_shapes: list[tuple[int, ...]] = []

    class StraightPolicy:
        def act(self, state: np.ndarray) -> int:
            observed_shapes.append(state.shape)
            return 0

    def make_policy(rng: np.random.Generator) -> StraightPolicy:
        del rng
        return StraightPolicy()

    runner.run_agent_experiment(
        "free-space-agent",
        make_policy,
        1,
        12,
        GameConfig(),
        tmp_path / "free-space-agent.csv",
        feature_mode="free_space",
    )

    assert observed_shapes
    assert set(observed_shapes) == {(14,)}
