import torch
import pytest

from snake_game.dqn import QNetwork
from snake_game.viewer import (
    end_status_content,
    game_over_color,
    load_dqn_checkpoint,
    main,
)


@pytest.mark.parametrize(
    ("feature_mode", "input_size"),
    [("basic", 11), ("free_space", 14)],
)
def test_load_dqn_checkpoint_preserves_feature_mode(
    tmp_path, feature_mode: str, input_size: int
) -> None:
    model = QNetwork(input_size)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "feature_mode": feature_mode,
            "input_size": input_size,
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    policy, loaded_mode = load_dqn_checkpoint(checkpoint_path)

    assert loaded_mode == feature_mode
    assert policy.model.input_size == input_size
    assert not policy.model.training


def test_load_dqn_checkpoint_rejects_mismatched_feature_metadata(tmp_path) -> None:
    model = QNetwork(14)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "feature_mode": "basic",
            "input_size": 14,
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="feature_mode and input_size"):
        load_dqn_checkpoint(checkpoint_path)


def test_agent_viewer_reports_missing_checkpoint(tmp_path, capsys) -> None:
    missing_checkpoint = tmp_path / "missing.pt"

    with pytest.raises(SystemExit) as exc_info:
        main(["--mode", "agent", "--checkpoint", str(missing_checkpoint)])

    assert exc_info.value.code == 2
    assert "No such file" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("reason", "title", "detail"),
    [
        ("wall", "GAME OVER", "WALL COLLISION"),
        ("self", "GAME OVER", "SELF COLLISION"),
        ("timeout", "TIME LIMIT", "STEP LIMIT REACHED"),
        ("win", "YOU WIN", "BOARD CLEARED"),
    ],
)
def test_end_status_explains_environment_end_reason(
    reason: str, title: str, detail: str
) -> None:
    actual_title, actual_detail, color = end_status_content(reason)

    assert actual_title == title
    assert actual_detail == detail
    assert len(color) == 3


def test_no_safe_move_is_included_with_actual_collision_message() -> None:
    title, detail, _ = end_status_content("wall", no_safe_move=True)

    assert title == "GAME OVER"
    assert detail == "WALL COLLISION - NO SAFE MOVE"


def test_game_over_pulse_alternates_between_visible_red_shades() -> None:
    first = game_over_color(0)
    next_phase = game_over_color(350)

    assert first != next_phase
    assert all(channel > 0 for channel in first)
    assert all(channel > 0 for channel in next_phase)
    assert first[0] > first[1]
    assert next_phase[0] > next_phase[1]
    assert game_over_color(700) == first
