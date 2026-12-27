"""Optional Pygame viewer for trained agents and baseline policies."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from snake_game import GameConfig, SnakeEnv
from snake_game.agent_api import ActionPolicy
from snake_game.environment import FeatureMode
from snake_game.policies import RandomPolicy, SafeRandomPolicy

_POLICY_STREAMS = {"random": 1, "safe-random": 2}
_GAME_OVER_COLORS = ((255, 64, 64), (170, 24, 36))


def _episode_seed(master_seed: int, episode_index: int, stream: int) -> int:
    sequence = np.random.SeedSequence([master_seed, episode_index, stream])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def end_status_content(
    end_reason: str, no_safe_move: bool = False
) -> tuple[str, str, tuple[int, int, int]]:
    if end_reason in ("wall", "self"):
        detail = "WALL COLLISION" if end_reason == "wall" else "SELF COLLISION"
        if no_safe_move:
            detail += " - NO SAFE MOVE"
        return "GAME OVER", detail, _GAME_OVER_COLORS[0]
    if end_reason == "timeout":
        return "TIME LIMIT", "STEP LIMIT REACHED", (255, 190, 64)
    if end_reason == "win":
        return "YOU WIN", "BOARD CLEARED", (100, 235, 140)
    return "", "", (240, 240, 240)


def game_over_color(elapsed_ms: int) -> tuple[int, int, int]:
    return _GAME_OVER_COLORS[(elapsed_ms // 350) % len(_GAME_OVER_COLORS)]


def load_dqn_checkpoint(
    checkpoint_path: str | Path,
) -> tuple[ActionPolicy, FeatureMode]:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyTorch is required to load a DQN checkpoint; install with "
            'python -m pip install -e ".[dqn]"'
        ) from exc

    from snake_game.dqn import DQNPolicy, QNetwork

    device = torch.device("cpu")
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a DQN checkpoint dictionary")

    input_size = checkpoint.get("input_size", 11)
    if input_size not in (11, 14):
        raise ValueError("checkpoint input_size must be 11 or 14")
    feature_mode = checkpoint.get(
        "feature_mode", "basic" if input_size == 11 else "free_space"
    )
    expected_input_size = {"basic": 11, "free_space": 14}.get(feature_mode)
    if expected_input_size is None or expected_input_size != input_size:
        raise ValueError("checkpoint feature_mode and input_size do not match")
    if "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint is missing model_state_dict")

    model = QNetwork(input_size).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return DQNPolicy(model, device), feature_mode


def run_viewer(
    seed: int = 0,
    width: int = 20,
    height: int = 20,
    fps: int = 10,
    mode: Literal["baseline", "agent"] = "agent",
    policy_name: Literal["random", "safe-random"] = "random",
    agent: ActionPolicy | None = None,
    feature_mode: FeatureMode = "basic",
) -> None:
    try:
        import pygame
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Pygame is required for the viewer; install with "
            'python -m pip install -e ".[viewer]"'
        ) from exc

    if fps < 1:
        raise ValueError("fps must be at least 1")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if mode not in ("baseline", "agent"):
        raise ValueError("mode must be baseline or agent")
    if policy_name not in _POLICY_STREAMS:
        raise ValueError("policy must be random or safe-random")
    if mode == "agent" and agent is None:
        raise ValueError("agent mode requires an ActionPolicy instance")
    if mode == "baseline" and agent is not None:
        raise ValueError("baseline mode does not accept an agent")
    env = SnakeEnv(
        GameConfig(width=width, height=height), feature_mode=feature_mode
    )

    pygame.init()
    cell_size = max(12, min(32, 600 // max(width, height)))
    board_width = width * cell_size
    board_height = height * cell_size
    status_height = 64
    screen = pygame.display.set_mode((board_width, board_height + status_height))
    captions = {
        "baseline": "Snake - Baseline Viewer",
        "agent": "Snake - Agent Viewer",
    }
    pygame.display.set_caption(captions[mode])
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    seed_index = 0
    env.reset(seed=_episode_seed(seed, seed_index, 0))
    policy: ActionPolicy | None = None
    if mode == "baseline":
        policy_rng = np.random.default_rng(
            _episode_seed(seed, seed_index, _POLICY_STREAMS[policy_name])
        )
        policy = (
            RandomPolicy(policy_rng)
            if policy_name == "random"
            else SafeRandomPolicy(policy_rng)
        )
    no_safe_move = False
    elapsed_ms = 0
    running = True

    while running:
        elapsed_ms += clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    running = False
                elif env.ended and event.key == pygame.K_r:
                    seed_index += 1
                    env.reset(seed=_episode_seed(seed, seed_index, 0))
                    elapsed_ms = 0
                    no_safe_move = False
                    if mode == "baseline":
                        policy_rng = np.random.default_rng(
                            _episode_seed(
                                seed, seed_index, _POLICY_STREAMS[policy_name]
                            )
                        )
                        policy = (
                            RandomPolicy(policy_rng)
                            if policy_name == "random"
                            else SafeRandomPolicy(policy_rng)
                        )

        if not running:
            break

        if not env.ended:
            step_interval = 1000.0 / fps
            while elapsed_ms >= step_interval and not env.ended:
                if mode == "baseline":
                    if policy is None:
                        raise RuntimeError("baseline policy was not initialized")
                    if isinstance(policy, SafeRandomPolicy) and not env.safe_actions():
                        no_safe_move = True
                    action = policy.act(env.state())
                else:
                    if agent is None:
                        raise RuntimeError("agent mode requires an ActionPolicy")
                    action = agent.act(env.state())
                env.step(action)
                elapsed_ms -= step_interval
        else:
            elapsed_ms = 0

        screen.fill((24, 28, 36))
        pygame.draw.rect(screen, (17, 20, 26), (0, 0, board_width, board_height))
        for x, y in env.snake:
            rect = pygame.Rect(
                x * cell_size + 1,
                y * cell_size + 1,
                cell_size - 2,
                cell_size - 2,
            )
            pygame.draw.rect(screen, (67, 190, 112), rect, border_radius=4)
        if env.food is not None:
            x, y = env.food
            rect = pygame.Rect(
                x * cell_size + 3,
                y * cell_size + 3,
                cell_size - 6,
                cell_size - 6,
            )
            pygame.draw.rect(screen, (232, 82, 82), rect, border_radius=cell_size // 2)

        shown_end_reason = env.end_reason
        status = (
            f"Score: {env.score}   Length: {len(env.snake)}   "
            f"End: {shown_end_reason}"
        )
        status_font_size = 24
        message_title, message_detail, message_color = end_status_content(
            env.end_reason, no_safe_move
        )
        if env.ended:
            if env.end_reason in ("wall", "self"):
                message_color = game_over_color(pygame.time.get_ticks())
            status_font = pygame.font.SysFont(None, status_font_size)
            title_font = pygame.font.Font(None, status_font_size)
            status_surface = status_font.render(status, True, (240, 240, 240))
            title_text = (
                f"  {message_title} - {message_detail}" if message_title else ""
            )
            title_surface = title_font.render(title_text, False, message_color)
            while (
                status_surface.get_width() + title_surface.get_width() + 16
                > board_width
                and status_font_size > 14
            ):
                status_font_size -= 2
                status_font = pygame.font.SysFont(None, status_font_size)
                title_font = pygame.font.Font(None, status_font_size)
                status_surface = status_font.render(status, True, (240, 240, 240))
                title_surface = title_font.render(title_text, False, message_color)
            screen.blit(status_surface, (8, board_height + 6))
            screen.blit(
                title_surface,
                (8 + status_surface.get_width(), board_height + 6),
            )
        else:
            screen.blit(font.render(status, True, (240, 240, 240)), (8, board_height + 6))
        if env.ended:
            help_text = "R restart | Q quit"
        elif mode == "baseline":
            help_text = f"{policy_name} baseline | R restart after end | Q quit"
        else:
            help_text = f"DQN agent ({feature_mode}) | R restart after end | Q quit"
        screen.blit(
            font.render(help_text, True, (190, 198, 210)),
            (8, board_height + 32),
        )
        pygame.display.flip()

    pygame.quit()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="View a Snake agent or baseline.")
    parser.add_argument("--mode", choices=("agent", "baseline"), default="agent")
    parser.add_argument(
        "--policy", choices=("random", "safe-random"), default="random"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="DQN checkpoint to play in agent mode",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--height", type=int, default=20)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        if args.mode == "agent":
            if args.checkpoint is None:
                parser.error("--checkpoint is required in agent mode")
            agent, feature_mode = load_dqn_checkpoint(args.checkpoint)
        else:
            if args.checkpoint is not None:
                parser.error("--checkpoint can only be used in agent mode")
            agent = None
            feature_mode = "basic"
        run_viewer(
            seed=args.seed,
            width=args.width,
            height=args.height,
            fps=args.fps,
            mode=args.mode,
            policy_name=args.policy,
            agent=agent,
            feature_mode=feature_mode,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
