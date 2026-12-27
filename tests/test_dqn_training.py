import json

import numpy as np
import torch

import snake_game.dqn_training as dqn_training
from snake_game import GameConfig


def test_optimizer_defaults_and_plain_sgd_configuration() -> None:
    defaults = dqn_training.DQNSettings()
    model = dqn_training.QNetwork(input_size=14)
    adam = dqn_training._create_optimizer(
        model, defaults.optimizer, defaults.learning_rate
    )
    sgd = dqn_training._create_optimizer(model, "sgd", 0.01)

    assert defaults.optimizer == "adam"
    assert defaults.learning_rate == 0.001
    assert isinstance(adam, torch.optim.Adam)
    assert adam.param_groups[0]["lr"] == 0.001
    assert isinstance(sgd, torch.optim.SGD)
    assert sgd.param_groups[0]["lr"] == 0.01
    assert sgd.defaults["momentum"] == 0.0


def test_cli_optimizer_and_learning_rate_are_passed_to_training(
    monkeypatch, tmp_path
) -> None:
    captured: dict[str, object] = {}

    def fake_train_seed(
        training_seed, steps, output_dir, **kwargs
    ) -> dict[str, object]:
        captured.update({
            "training_seed": training_seed,
            "steps": steps,
            "output_dir": output_dir,
            **kwargs,
        })
        return {}

    monkeypatch.setattr(dqn_training, "train_seed", fake_train_seed)

    dqn_training.main([
        "--steps", "10",
        "--seeds", "0",
        "--feature-mode", "free_space",
        "--optimizer", "sgd",
        "--learning-rate", "0.01",
        "--output-dir", str(tmp_path),
    ])

    settings = captured["settings"]
    assert isinstance(settings, dqn_training.DQNSettings)
    assert settings.optimizer == "sgd"
    assert settings.learning_rate == 0.01
    assert settings.input_size == 14
    assert settings.total_steps == 10


def test_training_episode_seeds_avoid_fixed_evaluation_and_final_ranges(
    monkeypatch,
) -> None:
    candidates = iter((10_000, 20_099, 1234))

    def fake_derived_seed(*args: int) -> int:
        del args
        return next(candidates)

    monkeypatch.setattr(
        dqn_training,
        "_derived_seed",
        fake_derived_seed,
    )

    result = dqn_training.derive_training_environment_seed(0, 0)

    assert result == 1234


def test_training_replays_final_timeout_state_before_environment_reset(
    monkeypatch, tmp_path
) -> None:
    class TimeoutEnv:
        def __init__(self, config: GameConfig) -> None:
            del config
            self.reset_count = 0

        def reset(self, seed: int | None = None):
            del seed
            self.reset_count += 1
            return np.zeros(11, dtype=np.uint8), {}

        def step(self, action: int):
            del action
            return (
                np.ones(11, dtype=np.uint8),
                0.0,
                False,
                True,
                {"score": 0, "steps": 1, "end_reason": "timeout"},
            )

    class RecordingReplay:
        def __init__(self) -> None:
            self.transition = None

        def add(self, state, action, reward, next_state, terminal) -> None:
            self.transition = (state, action, reward, next_state, terminal)

    env = TimeoutEnv(GameConfig())
    replay = RecordingReplay()

    def make_env(*args, **kwargs):
        del args
        del kwargs
        return env

    def make_replay(*args, **kwargs):
        del args
        del kwargs
        return replay

    monkeypatch.setattr(dqn_training, "SnakeEnv", make_env)
    monkeypatch.setattr(dqn_training, "ReplayBuffer", make_replay)

    def fake_evaluation(model, seeds, config, device, feature_mode="basic"):
        del model, seeds, config, device, feature_mode
        return [{
            "environment_seed": 10_000,
            "score": 0,
            "survival_steps": 1,
            "end_reason": "timeout",
        }]

    monkeypatch.setattr(dqn_training, "evaluate_model", fake_evaluation)
    dqn_training.train_seed(
        0,
        1,
        tmp_path,
        settings=dqn_training.DQNSettings(
            replay_capacity=4,
            batch_size=64,
            learning_starts=1,
            target_update_steps=1,
            total_steps=1,
            evaluation_interval=1,
        ),
    )

    assert replay.transition is not None
    assert np.array_equal(replay.transition[3], np.ones(11, dtype=np.uint8))
    assert replay.transition[4] is False
    assert env.reset_count == 2


def test_free_space_training_saves_mode_and_fourteen_input_checkpoint(
    monkeypatch, tmp_path
) -> None:
    def fake_evaluation(model, seeds, config, device, feature_mode):
        del model, seeds, config, device
        assert feature_mode == "free_space"
        return [{
            "environment_seed": 10_000,
            "score": 0,
            "survival_steps": 1,
            "end_reason": "wall",
        }]

    monkeypatch.setattr(dqn_training, "evaluate_model", fake_evaluation)
    dqn_training.train_seed(
        3,
        1,
        tmp_path,
        settings=dqn_training.DQNSettings(
            input_size=14,
            learning_starts=1,
            target_update_steps=1,
            total_steps=1,
            evaluation_interval=1,
        ),
        feature_mode="free_space",
    )

    output = tmp_path / "seed_3"
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)

    assert settings["feature_mode"] == "free_space"
    assert settings["dqn"]["input_size"] == 14
    assert settings["dqn"]["optimizer"] == "adam"
    assert settings["dqn"]["learning_rate"] == 0.001
    assert checkpoint["feature_mode"] == "free_space"
    assert checkpoint["input_size"] == 14
