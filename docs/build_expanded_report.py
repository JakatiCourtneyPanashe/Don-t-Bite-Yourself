"""Build the expanded Snake AI report from saved experiment results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import statistics
from collections import defaultdict
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
FINAL_ROOT = RESULTS / "final_test_20000_20099_20261226"
FIGURES = DOCS / "report_figures_final"
MARKDOWN_PATH = DOCS / "Snake_AI_Project_Report_Final_Expanded.md"
PDF_PATH = DOCS / "Snake_AI_Project_Report_Final_Expanded.pdf"

DQN_SOURCES = (
    ("DQN basic", "dqn_full_cpu_user_20261223", "basic", "DQN basic"),
    (
        "DQN free-space, Adam",
        "dqn_free_space_full_manual_20261223",
        "free_space",
        "DQN free_space Adam",
    ),
    (
        "DQN free-space, SGD 0.01",
        "dqn_free_space_sgd_lr0.01",
        "free_space",
        "DQN free_space SGD lr=0.01",
    ),
    (
        "DQN free-space, SGD 0.001",
        "dqn_free_space_sgd_lr0.001",
        "free_space",
        None,
    ),
)
GA_SOURCES = (
    ("GA free-space, 3M steps", "ga_free_space", "free_space", "GA free_space"),
    (
        "GA free-space, 6M steps",
        "ga_free_space_6m",
        "free_space",
        "GA free_space 6m",
    ),
)
FINAL_METHOD_ORDER = (
    "DQN free_space Adam",
    "DQN free_space SGD lr=0.01",
    "DQN basic",
    "GA free_space 6m",
    "GA free_space",
    "safe-random",
    "random",
)
FINAL_LABELS = {
    "DQN free_space Adam": "DQN free-space, Adam",
    "DQN free_space SGD lr=0.01": "DQN free-space, SGD 0.01",
    "DQN basic": "DQN basic",
    "GA free_space 6m": "GA free-space, 6M",
    "GA free_space": "GA free-space, 3M",
    "safe-random": "Safe-random",
    "random": "Random",
}
END_REASONS = ("wall", "self", "timeout", "win")
EVAL_SEEDS = tuple(range(10_000, 10_020))
TEST_SEEDS = tuple(range(20_000, 20_100))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_markdown_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    output = [
        "| " + " | ".join(write_markdown_cell(v) for v in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    output.extend(
        "| " + " | ".join(write_markdown_cell(v) for v in row) + " |"
        for row in rows
    )
    return "\n".join(output)


def load_experiment(source: tuple[str, str, str, str | None]) -> dict[str, object]:
    title, folder, mode, final_label = source
    seed_events: dict[int, list[dict[str, float | int]]] = {}
    settings_by_seed: dict[int, dict[str, object]] = {}
    runtimes: list[float] = []
    for seed in range(5):
        seed_dir = RESULTS / folder / f"seed_{seed}"
        settings = json.loads((seed_dir / "settings.json").read_text(
            encoding="utf-8"
        ))
        settings_by_seed[seed] = settings
        runtimes.append(float(settings.get("elapsed_seconds", 0.0)))
        rows = read_csv(seed_dir / "evaluation.csv")
        grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            grouped[int(row["training_step"])].append(row)
        events: list[dict[str, float | int]] = []
        for step, games in sorted(grouped.items()):
            if len(games) != len(EVAL_SEEDS):
                raise ValueError(
                    f"{seed_dir}: expected 20 games per checkpoint, got {len(games)}"
                )
            events.append({
                "training_step": step,
                "generation": int(games[0].get("generation") or 0),
                "mean_score": statistics.fmean(
                    int(game["score"]) for game in games
                ),
                "mean_survival": statistics.fmean(
                    int(game["survival_steps"]) for game in games
                ),
            })
        if len(events) != 20:
            raise ValueError(f"{seed_dir}: expected 20 evaluations")
        seed_events[seed] = events
    return {
        "title": title,
        "folder": folder,
        "mode": mode,
        "final_label": final_label,
        "seed_events": seed_events,
        "settings": settings_by_seed,
        "mean_runtime": statistics.fmean(runtimes),
        "runtime_sd": statistics.pstdev(runtimes),
    }


def summarize_training_run(run: dict[str, object]) -> dict[str, object]:
    by_seed = run["seed_events"]
    best_scores = []
    best_steps = []
    last_scores = []
    for seed in range(5):
        events = by_seed[seed]
        selected = max(
            events,
            key=lambda event: (
                float(event["mean_score"]),
                float(event["mean_survival"]),
            ),
        )
        best_scores.append(float(selected["mean_score"]))
        best_steps.append(int(selected["training_step"]))
        last_scores.append(float(events[-1]["mean_score"]))
    return {
        "best_mean": statistics.fmean(best_scores),
        "best_sd": statistics.pstdev(best_scores),
        "best_steps": best_steps,
        "last_mean": statistics.fmean(last_scores),
        "last_sd": statistics.pstdev(last_scores),
    }


def validate_final_data() -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    metadata = json.loads((FINAL_ROOT / "settings.json").read_text(
        encoding="utf-8"
    ))
    if tuple(metadata["environment_seeds"]) != TEST_SEEDS:
        raise ValueError("Final-test metadata does not contain exactly seeds 20000-20099")
    games = read_csv(FINAL_ROOT / "per_game_results.csv")
    summaries = read_csv(FINAL_ROOT / "summary.csv")
    per_seed = read_csv(FINAL_ROOT / "per_seed_summary.csv")
    if len(games) != 3500:
        raise ValueError(f"Expected 3500 final-test games, found {len(games)}")
    if {int(row["environment_seed"]) for row in games} != set(TEST_SEEDS):
        raise ValueError("Final-test game rows do not cover the expected seed range")
    by_method: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in summaries:
        by_method[row["method"]].append(row)
    if set(by_method) != set(FINAL_METHOD_ORDER):
        raise ValueError("Final-test method set does not match the report scope")
    if len(per_seed) != 35:
        raise ValueError(f"Expected 35 method/replicate summaries, found {len(per_seed)}")
    return games, by_method


def make_figures(
    dqn_runs: list[dict[str, object]],
    ga_runs: list[dict[str, object]],
    final_games: list[dict[str, str]],
    final_summaries: dict[str, list[dict[str, str]]],
) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 130,
    })

    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    colors_by_run = {
        "DQN basic": "#64748b",
        "DQN free-space, Adam": "#087e8b",
        "DQN free-space, SGD 0.01": "#ef8354",
        "DQN free-space, SGD 0.001": "#8f6bb3",
    }
    for run in dqn_runs:
        title = str(run["title"])
        events_by_seed = run["seed_events"]
        steps = sorted({
            int(event["training_step"])
            for events in events_by_seed.values()
            for event in events
        })
        means = []
        deviations = []
        for step in steps:
            scores = [
                float(next(
                    event["mean_score"]
                    for event in events_by_seed[seed]
                    if int(event["training_step"]) == step
                ))
                for seed in range(5)
            ]
            means.append(statistics.fmean(scores))
            deviations.append(statistics.pstdev(scores))
        x = np_steps = [step / 1000 for step in steps]
        color = colors_by_run[title]
        ax.plot(x, means, linewidth=1.8, color=color, label=title)
        ax.fill_between(
            x,
            [mean - sd for mean, sd in zip(means, deviations)],
            [mean + sd for mean, sd in zip(means, deviations)],
            color=color,
            alpha=0.12,
        )
    ax.set(
        title="DQN evaluation learning curves",
        xlabel="Training environment steps (thousands)",
        ylabel="Mean food score on 20 fixed evaluation games",
    )
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "dqn_learning_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ga_colors = ("#2a9d8f", "#e76f51")
    for index, run in enumerate(ga_runs):
        events_by_seed = run["seed_events"]
        positions = list(range(5, 101, 5))
        means = []
        deviations = []
        for eval_index in range(20):
            scores = [
                float(events_by_seed[seed][eval_index]["mean_score"])
                for seed in range(5)
            ]
            means.append(statistics.fmean(scores))
            deviations.append(statistics.pstdev(scores))
        x = np.array(positions)
        color = ga_colors[index]
        ax.plot(x, means, marker="o", markersize=3, color=color,
                linewidth=1.8, label=str(run["title"]))
        ax.fill_between(
            x,
            [mean - sd for mean, sd in zip(means, deviations)],
            [mean + sd for mean, sd in zip(means, deviations)],
            color=color,
            alpha=0.15,
        )
    ax.set(
        title="GA evaluation progress at evenly spaced budget checkpoints",
        xlabel="Share of per-seed training-step budget (%)",
        ylabel="Mean food score on 20 fixed evaluation games",
        xlim=(0, 100),
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "ga_budget_curves.png", bbox_inches="tight")
    plt.close(fig)

    method_order = list(FINAL_METHOD_ORDER)
    final_by_method = {row["method"]: row for rows in final_summaries.values()
                       for row in rows}
    per_seed_scores: dict[str, list[float]] = defaultdict(list)
    for row in read_csv(FINAL_ROOT / "per_seed_summary.csv"):
        per_seed_scores[row["method"]].append(float(row["mean_score"]))
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    y = np.arange(len(method_order))
    for y_pos, method in zip(y, method_order):
        row = final_by_method[method]
        mean = float(row["mean_score_across_seeds"])
        sd = float(row["population_sd_mean_score_across_seeds"])
        ax.errorbar(mean, y_pos, xerr=sd, fmt="o", color="#174a7e",
                    capsize=4, markersize=6, linewidth=1.6)
        values = per_seed_scores[method]
        offsets = np.linspace(-0.15, 0.15, len(values))
        ax.scatter(values, y_pos + offsets, color="#e76f51", s=18,
                   zorder=3, alpha=0.8)
    ax.set_yticks(y, [FINAL_LABELS[method] for method in method_order])
    ax.invert_yaxis()
    ax.set(
        title="Final-test mean food score by method",
        xlabel="Mean score; whiskers show population SD across five replicate means",
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_test_scores.png", bbox_inches="tight")
    plt.close(fig)

    counts = defaultdict(lambda: {reason: 0 for reason in END_REASONS})
    totals = defaultdict(int)
    for row in final_games:
        method = row["method"]
        totals[method] += 1
        counts[method][row["end_reason"]] += 1
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    y = np.arange(len(method_order))
    left = np.zeros(len(method_order))
    reason_colors = {
        "wall": "#f4a261",
        "self": "#d1495b",
        "timeout": "#2a9d8f",
        "win": "#457b9d",
    }
    for reason in END_REASONS:
        widths = np.array([
            100 * counts[method][reason] / totals[method]
            for method in method_order
        ])
        ax.barh(y, widths, left=left, color=reason_colors[reason],
                label=reason.capitalize(), edgecolor="white", linewidth=0.35)
        left += widths
    ax.set_yticks(y, [FINAL_LABELS[method] for method in method_order])
    ax.invert_yaxis()
    ax.set(
        title="Final-test episode endings",
        xlabel="Share of 500 games per method (%)",
        xlim=(0, 100),
    )
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.3))
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_test_endings.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    methods = [
        "DQN basic",
        "DQN free_space Adam",
        "DQN free_space SGD lr=0.01",
        "GA free_space",
        "GA free_space 6m",
    ]
    training_roots = {
        "DQN basic": "dqn_full_cpu_user_20261223",
        "DQN free_space Adam": "dqn_free_space_full_manual_20261223",
        "DQN free_space SGD lr=0.01": "dqn_free_space_sgd_lr0.01",
        "GA free_space": "ga_free_space",
        "GA free_space 6m": "ga_free_space_6m",
    }
    final_ordered = [final_by_method[method] for method in methods]
    x = np.arange(len(methods))
    for index, method in enumerate(methods):
        eval_scores = []
        for seed in range(5):
            seed_dir = RESULTS / training_roots[method] / f"seed_{seed}"
            events = read_csv(seed_dir / "evaluation.csv")
            grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
            for event in events:
                grouped[int(event["training_step"])].append(event)
            checkpoint_means = [
                (
                    statistics.fmean(int(event["score"]) for event in games),
                    statistics.fmean(int(event["survival_steps"]) for event in games),
                )
                for games in grouped.values()
            ]
            eval_scores.append(max(checkpoint_means)[0])
        final_row = final_ordered[index]
        final_mean = float(final_row["mean_score_across_seeds"])
        final_sd = float(final_row["population_sd_mean_score_across_seeds"])
        ax.scatter(index - 0.11, statistics.fmean(eval_scores), marker="s",
                   color="#6c757d", s=40,
                   label="Best evaluation-set checkpoint" if index == 0 else None)
        ax.errorbar(index + 0.11, final_mean, yerr=final_sd, fmt="o",
                    capsize=3, color="#087e8b",
                    label="Final-test mean ± SD" if index == 0 else None)
    ax.set_xticks(x, ["Basic", "Adam\nfree-space", "SGD .01\nfree-space",
                      "GA 3M", "GA 6M"])
    ax.set(
        title="Checkpoint selection versus unseen final-test performance",
        ylabel="Mean score across five training-seed checkpoints",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_vs_final_test.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.axis("off")
    for xcell in range(10):
        for ycell in range(7):
            ax.add_patch(plt.Rectangle(
                (xcell, ycell), 1, 1, facecolor="#e8f4ec",
                edgecolor="#c8d6cf", linewidth=0.5,
            ))
    for cell in ((3, 3), (2, 3), (1, 3), (1, 2)):
        ax.add_patch(plt.Rectangle(
            cell, 1, 1, facecolor="#377eb8", edgecolor="white"
        ))
    ax.text(3.5, 3.5, "H", color="white", ha="center", va="center",
            fontweight="bold")
    ax.add_patch(plt.Circle((7.5, 4.5), 0.32, color="#e63946"))
    ax.text(7.5, 4.5, "F", color="white", ha="center", va="center",
            fontweight="bold")
    ax.annotate("straight", xy=(4.5, 3.5), xytext=(5.4, 3.5),
                arrowprops={"arrowstyle": "->", "color": "#111827"},
                va="center", fontsize=9)
    ax.annotate("left", xy=(3.5, 4.5), xytext=(4.7, 5.2),
                arrowprops={"arrowstyle": "->", "color": "#111827"},
                fontsize=9)
    ax.annotate("right", xy=(3.5, 2.5), xytext=(4.8, 1.8),
                arrowprops={"arrowstyle": "->", "color": "#111827"},
                fontsize=9)
    ax.text(0.1, 6.35, "Illustrative board state: head H, body, and food F",
            fontsize=10, fontweight="bold")
    ax.text(0.1, 0.15,
            "Green cells illustrate open board area; feature values are computed by flood fill after each hypothetical action.",
            fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "state_representation_schematic.png",
                bbox_inches="tight")
    plt.close(fig)


def build_report_markdown(
    dqn_runs: list[dict[str, object]],
    ga_runs: list[dict[str, object]],
    final_games: list[dict[str, str]],
    final_summaries: dict[str, list[dict[str, str]]],
) -> str:
    training_runs = dqn_runs + ga_runs
    training_stats = {str(run["title"]): summarize_training_run(run)
                      for run in training_runs}
    summary_by_method = {
        row["method"]: row
        for rows in final_summaries.values() for row in rows
    }
    per_seed = read_csv(FINAL_ROOT / "per_seed_summary.csv")
    score_by_method_seed = {
        (row["method"], int(row["replicate_seed"])): float(row["mean_score"])
        for row in per_seed
    }

    lines = [
        "# Comparing AI Methods for Autonomous Snake Game Playing",
        "",
        "## Final-test report with expanded analysis",
        "",
        "**Introduction to Artificial Intelligence · Project Option 2 · December 2026**",
        "",
        "<!-- pagebreak -->",
        "",
        "## Executive summary",
        "",
        "This study compares a Deep Q-Network (DQN), a genetic algorithm (GA), and two random baselines in a seeded 20 × 20 Snake environment. It evaluates state representation, optimizer choice, and GA training budget. The main held-out test contains 100 environment seeds (20000–20099); each trained checkpoint is tested on all 100 games, and each random baseline is repeated with five policy seeds.",
        "",
        "Free-space DQN with Adam achieved the highest final-test mean: **98.12 food (population SD 5.19 across five trained seeds)**. Free-space DQN with SGD at 0.01 scored 94.13 ± 3.51, and basic-state DQN scored 35.04 ± 4.01. The GA scored 25.74 ± 9.75 after 3 million training steps and 33.04 ± 4.06 after 6 million. Random and safe-random scored 0.11 ± 0.03 and 0.67 ± 0.10, respectively.",
        "",
        "The free-space features were associated with a substantial improvement for DQN under the tested settings: its mean rose by 63.08 food over basic DQN, and each of the five seed-index comparisons favored free-space. Doubling GA's budget improved the mean by 7.30 food, but the run remained below both free-space DQN variants. These are descriptive results from five training runs per method, not statistical proof that one method is universally superior.",
        "",
        "## 1. Problem and environment",
        "",
        "Snake is a sequential control problem: each action changes the board, and a locally safe move can lead into a future trap. The agent chooses one of three relative actions—straight, left, or right—so it cannot directly reverse into itself. The objective is to eat food while avoiding wall and self-collisions.",
        "",
        markdown_table(
            ["Environment item", "Setting"],
            [
                ["Board", "20 × 20 cells"],
                ["Initial snake", "Length 3, heading right"],
                ["Actions", "Straight / turn left / turn right"],
                ["Reward", "+10 for food; −10 for death; 0 per ordinary step"],
                ["Score", "Number of food items eaten"],
                ["No-food timeout", "Truncate after min(100 × current length, 400) steps without food"],
                ["Winning condition", "Fill the board"],
            ],
        ),
        "",
        "A timeout is distinct from death: it ends an episode to prevent unproductive circling but is not assigned the death reward. The final-test runs use this normal environment rule. The GA's additional 1,000-step training-game cap is not used in final evaluation.",
        "",
        "![Illustrative board-state schematic](report_figures_final/state_representation_schematic.png)",
        "",
        "*Figure 1. Schematic illustration of the state/action interface, not a recorded game. H marks the head, F marks food, and the three relative choices are shown. The free-space inputs estimate reachable empty board area after each hypothetical move.*",
        "",
        "## 2. Methods",
        "",
        "### 2.1 State representations",
        "",
        "The **basic** observation has 11 values: three danger flags (straight, left, right), four one-hot heading values, and four food-direction indicators (up, down, left, right). The **free-space** observation appends three normalized reachable-empty-cell fractions, one for each relative action, producing 14 inputs. For each action, the environment imagines the next move and flood-fills the remaining empty cells. A deadly move returns 0; a move that fills the board returns 1. This is a one-move reachability cue, not a multi-step plan.",
        "",
        "![DQN learning curves](report_figures_final/dqn_learning_curves.png)",
        "",
        "*Figure 2. Mean evaluation food score at DQN checkpoints. Shading is ± one population SD across the five training-seed checkpoint means. Each checkpoint is averaged over 20 fixed evaluation environments.*",
        "",
        "### 2.2 Deep Q-Network",
        "",
        "Each DQN maps its observation through one 64-unit ReLU hidden layer to three action values. DQN training used epsilon-greedy actions (epsilon decreases from 1.0 to 0.05 over 50,000 steps), a 50,000-transition uniform replay buffer, batch size 64, updates after 1,000 steps, discount factor 0.95, Huber loss, and a target-network copy every 1,000 steps. The per-seed budget was 200,000 environment steps.",
        "",
        "For a transition, the target is reward plus the discounted maximum target-network value at the next state. Bootstrapping is masked on death or win but retained on timeout truncation. Evaluation action selection is greedy. DQN comparisons include basic DQN with Adam 0.001, free-space DQN with Adam 0.001, and free-space DQN with plain SGD at 0.01. The separate free-space SGD 0.001 run is included in training-curve analysis but was not part of this final-test set.",
        "",
        "### 2.3 Genetic algorithm",
        "",
        "The GA chromosome is the 1,155 float parameters (weights and biases) of the 14–64–3 network. Individuals select the action with the largest output; no backpropagation is used. The base GA starts with 50 individuals, evaluates each over three games per generation, uses mean food score as fitness and mean survival only to break ties, selects parents by size-3 tournaments, uses uniform crossover and Gaussian mutation (per-parameter probability 0.01, standard deviation 0.1), and copies the best two individuals unchanged.",
        "",
        "Within a generation, all individuals see the same three training environment seeds; seeds change between generations. Training games stop at the normal no-food timeout or the additional 1,000-step GA cap. The base and doubled-budget runs each have 20 evaluations on the fixed 20 evaluation seeds; those evaluation games do not use the training cap. The two budgets are 3,000,000 and 6,000,000 training environment steps per seed.",
        "",
        "![GA budget curves](report_figures_final/ga_budget_curves.png)",
        "",
        "*Figure 3. GA mean evaluation score over the scheduled evaluation checkpoints, aligned by percentage of each run's training budget. Shading is ± one population SD across five trained seeds. GA evaluations occur at completed-generation boundaries, so actual logged step values can fall after their nominal evenly spaced targets.*",
        "",
        "### 2.4 Baselines",
        "",
        "The random policy samples among the three relative actions without safety filtering. Safe-random first removes immediately lethal actions, then samples from the remaining actions. Neither baseline learns. Each was run with policy seeds 0–4 on the same 100 final-test environment seeds.",
        "",
        "## 3. Experimental protocol",
        "",
        "The training runs use training seeds 0–4. DQN checkpoints are evaluated every 10,000 training steps on environment seeds 10000–10019. GA checkpoints are evaluated at 20 budget targets on those same evaluation environments. Training environment seeds exclude the evaluation and final-test ranges.",
        "",
        "For the final test, each of the five trained models for each method plays 100 games on the shared, previously reserved environment seeds 20000–20099. This gives 500 games per trained method. Each baseline also has five independently seeded policy replicates playing those same 100 environments, also 500 games per baseline. Across five trained methods and two baselines, the test contains 3,500 episode rows. Trained policies use greedy actions; environment rules are unmodified; no GA training cap applies.",
        "",
        "The per-seed score is the mean over that seed's 100 final-test games. Reported score standard deviations are **population SDs across the five per-seed means** (ddof=0), not SDs over the 100 games. Survival is reported as mean environment steps, and ending counts aggregate the 500 episodes for each method. With five replicates, uncertainty summaries are descriptive; no significance test is claimed.",
        "",
        "## 4. Training behavior",
        "",
        "### 4.1 DQN checkpoints",
        "",
        "The basic DQN made most of its gains early and then fluctuated around roughly 27–32 mean food on evaluation games. Free-space Adam improved quickly, reaching 94.49 at 40,000 steps, but its evaluation mean later declined and ended at 82.30 at 200,000. Free-space SGD 0.01 learned more slowly: it remained near zero through the first 20,000 steps, then rose through the middle of training and ended at 94.10. Its best evaluation checkpoint mean was 99.76.",
        "",
        "By contrast, free-space SGD at 0.001 did not learn effectively within the same 200,000-step schedule: its mean best evaluation checkpoint was 4.44 ± 4.87, and its final checkpoint mean was 1.31 ± 2.17. This supports a strong learning-rate sensitivity for this plain-SGD setup. It does not show that SGD generally requires a larger rate; only two rates were tried.",
        "",
        markdown_table(
            ["DQN evaluation step", "Basic", "Free-space Adam", "Free-space SGD 0.01", "Free-space SGD 0.001"],
            _dqn_milestone_rows(dqn_runs),
        ),
        "",
        "Each cell above is mean evaluation food ± population SD across the five training seeds at that checkpoint. The trajectory plot is more informative than a single endpoint because the best and last checkpoints differ, especially for free-space Adam.",
        "",
        "### 4.2 GA budgets and training cap",
        "",
        "At 3 million steps, mean evaluation score increased from 0.72 at the first scheduled checkpoint to 22.48 at the last. At 6 million, it rose from 0.41 to 30.06 at the last checkpoint, with an intermediate peak in the group mean. The per-seed best checkpoint means were 24.51 ± 9.81 for 3M and 35.30 ± 3.59 for 6M. The longer run improved four of five corresponding seed-index test means, although one declined.",
        "",
        "The training-game cap was reached in 2,230 of 47,904 logged games (4.66%) in the 3M run and 10,217 of 72,130 (14.16%) in the 6M run. The higher share at 6M is consistent with the evolved policies surviving long enough to encounter the cap more often; this is descriptive and may also reflect the different generation/game composition over the longer run.",
        "",
        markdown_table(
            ["GA budget", "Training games at cap / total", "Cap share", "Completed generations by seeds 0–4"],
            _ga_cap_rows(ga_runs),
        ),
        "",
        markdown_table(
            ["GA budget", "Training seed", "Completed generations", "Games at cap / total", "Cap share"],
            _ga_per_seed_cap_rows(ga_runs),
        ),
        "",
        "Mean saved training wall-clock time was 255.6 seconds per basic-DQN seed, 1,363.5 seconds for free-space Adam, 1,023.7 seconds for free-space SGD 0.01, and 5,660.6 / 13,127.5 seconds for the 3M / 6M GA runs. These are recorded run times, not a controlled benchmark; hardware load, software versions, and the different work per environment step prevent interpreting them as a pure algorithm-speed comparison.",
        "",
        "## 5. Final-test results",
        "",
        "### 5.1 Score, survival, and ending outcomes",
        "",
        "![Final-test score means](report_figures_final/final_test_scores.png)",
        "",
        "*Figure 4. Final-test mean score for each method. Blue whiskers show population SD across five replicate means; orange points show individual seed-level means.*",
        "",
        markdown_table(
            ["Method", "Food score mean ± SD", "Mean survival steps ± SD", "Wall / self / timeout / win (500 games)"],
            _final_result_rows(final_summaries),
        ),
        "",
        "![Final-test ending outcomes](report_figures_final/final_test_endings.png)",
        "",
        "*Figure 5. Distribution of episode end reasons across the 500 final-test games per method.*",
        "",
        "No method won by filling the board. Self-collision was the dominant ending for every learned method. Free-space DQN ended by self-collision in 478/500 games with Adam and 412/500 with SGD 0.01; the basic DQN self-collided in 482/500. Free-space Adam had only three timeouts, while the 3M GA had 99 and the 6M GA had 34. Safe-random's 475 timeouts show that avoiding immediate danger often kept it alive but did not make it effective at finding food.",
        "",
        "### 5.2 Scores for each trained seed",
        "",
        "The following table shows the five seed-level mean scores used for the cross-seed summaries. For the baselines, the replicate seed is the policy RNG seed rather than a learned-model seed.",
        "",
        markdown_table(
            ["Method", "Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4"],
            _final_per_seed_rows(per_seed),
        ),
        "",
        "### 5.3 Best evaluation checkpoint versus final test",
        "",
        "Model selection uses evaluation-seed performance, so it can favor checkpoints that happened to fit those 20 environments. The final test uses a separate 100-seed range. Across five training runs, the selected evaluation mean was 38.57 for basic DQN, 99.05 for free-space Adam, 99.76 for free-space SGD 0.01, 24.51 for GA 3M, and 35.30 for GA 6M. The corresponding final-test means were 35.04, 98.12, 94.13, 25.74, and 33.04.",
        "",
        "The evaluation-to-test gaps were modest for Adam and GA, but larger for SGD 0.01 (5.63 food) and GA 6M (2.26). GA 3M's final-test mean exceeded its selected evaluation mean by 1.23. This is not a contradiction: the two score means use different environment seeds. In particular, the results do not show that checkpoint selection always overestimates performance; they show why the reserved test set is needed.",
        "",
        "![Selected evaluation versus final test](report_figures_final/selection_vs_final_test.png)",
        "",
        "*Figure 6. Selected checkpoint means on the 20 evaluation games compared with final-test means on 100 unseen games; final-test whiskers show population SD across five trained seeds.*",
        "",
        "## 6. Interpretation",
        "",
        "### 6.1 State information had the largest measured effect",
        "",
        "At the same DQN training budget and Adam settings, free-space DQN exceeded basic DQN by 63.08 food per 100-game seed mean on the final test (98.12 versus 35.04). Every corresponding training-seed comparison favored free-space, with differences from 52.90 to 71.02. The result is consistent with the added reachability values helping the policy distinguish open regions from locally safe but confining moves. Because the experiment changes the observation representation rather than directly measuring the agent's reasoning, this is a plausible explanation, not a causal account of individual decisions.",
        "",
        "The score gain also came with much longer survival: 2,598 mean steps for free-space Adam versus 563 for basic DQN. Yet self-collision remained common. The three free-space values estimate reachable space after one hypothetical move; they do not plan the snake's full future route or guarantee that the tail remains reachable.",
        "",
        "### 6.2 Optimizer results depend on the learning rate",
        "",
        "Free-space SGD at 0.01 produced 94.13 ± 3.51 final-test food, 3.98 lower than Adam's 98.12 ± 5.19. Adam was higher in three of the five corresponding seed-index comparisons, while SGD was higher in two. With only five trained seeds, this small average difference does not establish a reliable optimizer ranking. SGD 0.001's weak training evaluation performance demonstrates that copying Adam's nominal learning rate to plain SGD was ineffective in this configuration; the 0.01 result shows that increasing the rate made SGD viable.",
        "",
        "### 6.3 More GA steps helped, but the comparison is not compute-matched",
        "",
        "Doubling GA's environment-step budget raised final-test mean from 25.74 to 33.04 and reduced across-seed SD from 9.75 to 4.06. Differences at matching seed indices were −1.55, +21.04, +2.39, +1.94, and +12.69, so the aggregate improvement was driven mainly by the weaker second and fifth runs. The 6M GA still scored 65.07 below free-space Adam.",
        "",
        "The GA used 15 or 30 times as many environment steps per seed as DQN, but this is not a fair compute comparison by itself. A GA step is one game transition, while each generation evaluates many whole games, and training games can terminate at the extra 1,000-step cap. Conversely, DQN performs neural-network updates after warm-up, and free-space inference computes flood-fill features. Logged wall-clock times are therefore useful context but do not isolate algorithmic efficiency.",
        "",
        "### 6.4 Failure modes explain score and survival together",
        "",
        "The trained models mostly ended by self-collision, indicating they learned to avoid walls but still failed to manage their own growing body over long trajectories. SGD 0.01 had more wall endings than Adam (73 versus 19), though fewer self-endings (412 versus 478); it also had 15 timeouts versus Adam's three. GA 3M had the largest timeout count among learned models, suggesting some runs survived long periods without finding food. Safe-random shows the limitation of one-step safety: it avoids many immediate deaths, but its timeout-heavy games yield less than one food on average.",
        "",
        "## 7. Limitations and threats to validity",
        "",
        "- **Only five independent training seeds per method.** Population SD describes seed-to-seed variability; it is not a confidence interval and does not establish statistical significance.",
        "- **Checkpoint selection uses the evaluation set.** Selecting the best of 20 checkpoints can adapt to those evaluation environments. The independent final set reduces, but does not eliminate, selection effects.",
        "- **One board, reward design, and architecture.** The conclusions apply to this 20 × 20 environment, these features, and the 64-unit network; other sizes or rewards may change the ranking.",
        "- **Different training budgets and transition costs.** DQN uses 200,000 steps, GA uses 3M or 6M, and only GA has the 1,000-step training cap. Equal transition counts would not imply equal compute.",
        "- **State detail differs.** GA and expanded DQN use 14 inputs, while basic DQN uses 11. The state-representation comparison is specifically a DQN comparison; the GA comparison uses free-space.",
        "- **The final test is a single fixed seed range.** All methods use the same environments for controlled comparison, but results may differ on other ranges or game configurations.",
        "- **No wins occurred.** The board-clearing behavior remains untested as a successful outcome in this dataset.",
        "",
        "## 8. Conclusion",
        "",
        "The strongest result is the improvement associated with the free-space observation for DQN: 98.12 mean food on the final test, compared with 35.04 for the basic observation under otherwise matched DQN settings. Free-space SGD at 0.01 also performed strongly at 94.13, while SGD at 0.001 did not learn effectively within the recorded budget. This demonstrates that optimizer comparisons must tune learning rate rather than assume the Adam setting transfers directly.",
        "",
        "The GA benefited from a longer budget, rising from 25.74 to 33.04 mean final-test food, but its performance remained lower and more variable than free-space DQN. All learned agents still mostly died by self-collision, so the next useful experiment is to test features or planning mechanisms that reason about future body movement and tail accessibility, while retaining a separate held-out evaluation set.",
        "",
        "## 9. Reproducibility and provenance",
        "",
        "This report was generated from the saved training logs and final-test files in the repository. The final-test metadata records the game configuration, environment seeds, replicate seeds, and the absence of an episode step cap. Each trained model is loaded from that run's `seed_N/best.pt` checkpoint. The analysis uses the existing per-game final-test rows; it does not rerun training or final evaluation.",
        "",
        markdown_table(
            ["Result group", "Saved results"],
            [
                ["Final-test per-game rows and summaries", "`results/final_test_20000_20099_20261226/`"],
                ["Basic DQN training/evaluation", "`results/dqn_full_cpu_user_20261223/`"],
                ["Free-space Adam DQN", "`results/dqn_free_space_full_manual_20261223/`"],
                ["Free-space SGD 0.01 DQN", "`results/dqn_free_space_sgd_lr0.01/`"],
                ["Free-space SGD 0.001 training-only comparison", "`results/dqn_free_space_sgd_lr0.001/`"],
                ["GA 3M / 6M", "`results/ga_free_space/` and `results/ga_free_space_6m/`"],
            ],
        ),
        "",
        "## References",
        "",
        "1. Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.",
        "2. Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*.",
        "3. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.",
        "4. Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.",
        "",
        "## Appendix A. Final-test accounting",
        "",
        "The five trained methods each contribute 5 × 100 = 500 games. Random and safe-random each contribute 5 policy seeds × 100 environments = 500 games. Total: 3,500 per-game rows across 35 method/replicate groups. End counts in the main table sum to 500 games per method; rates and means use those same rows.",
        "",
        "## Appendix B. Full checkpoint curves",
        "",
        "The figures show all 20 evaluation checkpoints. Exact per-checkpoint values, GA steps/generation, and final-test per-game records remain available in the CSV sources listed above.",
        "",
    ]
    return "\n".join(lines)


def _dqn_milestone_rows(dqn_runs: list[dict[str, object]]) -> list[list[object]]:
    targets = (10_000, 20_000, 50_000, 100_000, 150_000, 200_000)
    rows = []
    for target in targets:
        row: list[object] = [f"{target:,}"]
        for run in dqn_runs:
            scores = []
            for seed in range(5):
                event = next(
                    item for item in run["seed_events"][seed]
                    if int(item["training_step"]) == target
                )
                scores.append(float(event["mean_score"]))
            row.append(
                f"{statistics.fmean(scores):.2f} ± {statistics.pstdev(scores):.2f}"
            )
        rows.append(row)
    return rows


def _ga_cap_rows(ga_runs: list[dict[str, object]]) -> list[list[object]]:
    rows = []
    for run in ga_runs:
        total_games = total_caps = 0
        generation_counts = []
        for seed in range(5):
            seed_dir = RESULTS / str(run["folder"]) / f"seed_{seed}"
            games = read_csv(seed_dir / "training_games.csv")
            total_games += len(games)
            total_caps += sum(
                row["hit_step_cap"].lower() in ("true", "1")
                for row in games
            )
            generation_counts.append(
                len(read_csv(seed_dir / "generations.csv"))
            )
        budget = int(run["settings"][0]["step_budget"])
        rows.append([
            f"{budget:,}",
            f"{total_caps:,} / {total_games:,}",
            f"{100 * total_caps / total_games:.2f}%",
            ", ".join(str(value) for value in generation_counts),
        ])
    return rows


def _ga_per_seed_cap_rows(
    ga_runs: list[dict[str, object]],
) -> list[list[object]]:
    rows = []
    for run in ga_runs:
        budget = int(run["settings"][0]["step_budget"])
        for seed in range(5):
            seed_dir = RESULTS / str(run["folder"]) / f"seed_{seed}"
            games = read_csv(seed_dir / "training_games.csv")
            cap_count = sum(
                row["hit_step_cap"].lower() in ("true", "1")
                for row in games
            )
            rows.append([
                f"{budget:,}",
                seed,
                len(read_csv(seed_dir / "generations.csv")),
                f"{cap_count} / {len(games)}",
                f"{100 * cap_count / len(games):.2f}%",
            ])
    return rows


def _final_result_rows(
    final_summaries: dict[str, list[dict[str, str]]],
) -> list[list[object]]:
    by_method = {
        row["method"]: row
        for rows in final_summaries.values() for row in rows
    }
    rows = []
    for method in FINAL_METHOD_ORDER:
        row = by_method[method]
        survival_sd = float(row["population_sd_mean_survival_across_seeds"])
        rows.append([
            FINAL_LABELS[method],
            (
                f"{float(row['mean_score_across_seeds']):.2f} ± "
                f"{float(row['population_sd_mean_score_across_seeds']):.2f}"
            ),
            (
                f"{float(row['mean_survival_steps_across_seeds']):.1f} ± "
                f"{survival_sd:.1f}"
            ),
            " / ".join(str(int(row[f"{reason}_count"])) for reason in END_REASONS),
        ])
    return rows


def _final_per_seed_rows(
    per_seed: list[dict[str, str]],
) -> list[list[object]]:
    score_map = {
        (row["method"], int(row["replicate_seed"])): float(row["mean_score"])
        for row in per_seed
    }
    return [
        [
            FINAL_LABELS[method],
            *[f"{score_map[(method, seed)]:.2f}" for seed in range(5)],
        ]
        for method in FINAL_METHOD_ORDER
    ]


def render_pdf(markdown: str) -> None:
    font_path = font_manager.findfont("DejaVu Sans")
    bold_path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold")
    )
    mono_path = font_manager.findfont("DejaVu Sans Mono")
    pdfmetrics.registerFont(TTFont("ReportSans", font_path))
    pdfmetrics.registerFont(TTFont("ReportSans-Bold", bold_path))
    pdfmetrics.registerFont(TTFont("ReportMono", mono_path))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="ReportSans-Bold",
        fontSize=24, leading=29, textColor=colors.HexColor("#15324b"),
        alignment=TA_CENTER, spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="ReportSubtitle", parent=styles["Normal"], fontName="ReportSans",
        fontSize=12, leading=16, textColor=colors.HexColor("#436174"),
        alignment=TA_CENTER, spaceAfter=18,
    ))
    styles.add(ParagraphStyle(
        name="ReportH1", parent=styles["Heading1"], fontName="ReportSans-Bold",
        fontSize=17, leading=21, textColor=colors.HexColor("#15324b"),
        spaceBefore=9, spaceAfter=8, keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        name="ReportH2", parent=styles["Heading2"], fontName="ReportSans-Bold",
        fontSize=12.5, leading=16, textColor=colors.HexColor("#087e8b"),
        spaceBefore=8, spaceAfter=5, keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        name="ReportBody", parent=styles["BodyText"], fontName="ReportSans",
        fontSize=8.5, leading=12.2, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="ReportCaption", parent=styles["BodyText"], fontName="ReportSans",
        fontSize=7.4, leading=10, textColor=colors.HexColor("#52616b"),
        alignment=TA_CENTER, spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="ReportBullet", parent=styles["BodyText"], fontName="ReportSans",
        fontSize=8.3, leading=11.5, leftIndent=13, firstLineIndent=-8,
        spaceAfter=3,
    ))
    styles.add(ParagraphStyle(
        name="ReportTable", parent=styles["BodyText"], fontName="ReportSans",
        fontSize=7.2, leading=9.2,
    ))
    styles.add(ParagraphStyle(
        name="ReportTableHeader", parent=styles["BodyText"],
        fontName="ReportSans-Bold", fontSize=7.2, leading=9.2,
        textColor=colors.white,
    ))

    story = []
    lines = markdown.splitlines()
    index = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            text = " ".join(line.strip() for line in paragraph)
            story.append(Paragraph(_inline_markdown(text), styles["ReportBody"]))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        if not line.strip():
            flush_paragraph()
            index += 1
            continue
        if line.startswith("|"):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].startswith("|"):
                table_lines.append(lines[index])
                index += 1
            cells = []
            for row_index, table_line in enumerate(table_lines):
                row = [cell.strip() for cell in table_line.strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-{3,}:?", cell) for cell in row):
                    continue
                style = (
                    styles["ReportTableHeader"] if row_index == 0
                    else styles["ReportTable"]
                )
                cells.append([
                    Paragraph(_inline_markdown(cell), style) for cell in row
                ])
            if cells:
                column_count = len(cells[0])
                usable = A4[0] - 34 * mm
                if column_count == 2:
                    widths = [usable * 0.31, usable * 0.69]
                elif column_count >= 5:
                    widths = [usable * 0.30] + [
                        usable * 0.70 / (column_count - 1)
                    ] * (column_count - 1)
                else:
                    widths = [usable / column_count] * column_count
                table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174a7e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cad5df")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                     [colors.white, colors.HexColor("#f2f6f9")]),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.extend([table, Spacer(1, 7)])
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line.strip())
        if image_match:
            flush_paragraph()
            image_path = (DOCS / image_match.group(2)).resolve()
            image = Image(str(image_path))
            max_width = A4[0] - 38 * mm
            max_height = 142 * mm
            factor = min(max_width / image.imageWidth, max_height / image.imageHeight)
            image.drawWidth = image.imageWidth * factor
            image.drawHeight = image.imageHeight * factor
            story.extend([image, Spacer(1, 3)])
            index += 1
            continue
        if line.startswith("# "):
            flush_paragraph()
            story.extend([
                Spacer(1, 34 * mm),
                Paragraph(_inline_markdown(line[2:]), styles["ReportTitle"]),
            ])
        elif line.startswith("## "):
            flush_paragraph()
            text = line[3:]
            if text == "Final-test report with expanded analysis":
                story.append(Paragraph(text, styles["ReportSubtitle"]))
            elif text == "Executive summary":
                story.extend([
                    Paragraph(_inline_markdown(text), styles["ReportH1"]),
                ])
            else:
                story.append(Paragraph(
                    _inline_markdown(text), styles["ReportH1"]
                ))
        elif line.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(
                _inline_markdown(line[4:]), styles["ReportH2"]
            ))
        elif line.startswith("*Figure "):
            flush_paragraph()
            story.append(Paragraph(
                _inline_markdown(line.strip("*")), styles["ReportCaption"]
            ))
        elif line.strip() == "<!-- pagebreak -->":
            flush_paragraph()
            story.append(PageBreak())
        elif line.startswith("- "):
            flush_paragraph()
            story.append(Paragraph(
                "• " + _inline_markdown(line[2:]), styles["ReportBullet"]
            ))
        elif re.match(r"^\d+\.\s", line):
            flush_paragraph()
            story.append(Paragraph(
                _inline_markdown(line), styles["ReportBullet"]
            ))
        elif line.startswith("**Introduction to Artificial Intelligence"):
            flush_paragraph()
            story.extend([
                Spacer(1, 3 * mm),
                Paragraph(_inline_markdown(line.strip("*")),
                          styles["ReportSubtitle"]),
                Spacer(1, 28 * mm),
            ])
        else:
            paragraph.append(line)
        index += 1
    flush_paragraph()

    def page_footer(canvas, document) -> None:
        canvas.saveState()
        width, _ = A4
        canvas.setStrokeColor(colors.HexColor("#d6e0e7"))
        canvas.line(17 * mm, 14 * mm, width - 17 * mm, 14 * mm)
        canvas.setFont("ReportSans", 7)
        canvas.setFillColor(colors.HexColor("#52616b"))
        canvas.drawString(17 * mm, 9 * mm, "Snake AI · final-test analysis")
        canvas.drawRightString(width - 17 * mm, 9 * mm, str(document.page))
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title="Comparing AI Methods for Autonomous Snake Game Playing",
        author="Snake AI course project",
        subject="Final test and expanded analysis of DQN and genetic algorithm results",
    )
    document.build(story, onFirstPage=page_footer, onLaterPages=page_footer)


def _inline_markdown(text: str) -> str:
    safe = escape(text, quote=False)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"\*(.+?)\*", r"<i>\1</i>", safe)
    safe = re.sub(
        r"`(.+?)`",
        r'<font name="ReportMono">\1</font>',
        safe,
    )
    safe = safe.replace("−", "&#8722;").replace("×", "&#215;")
    return safe


def main() -> None:
    if MARKDOWN_PATH.exists() or PDF_PATH.exists() or FIGURES.exists():
        raise FileExistsError(
            "Expanded report outputs already exist; refusing to overwrite."
        )
    final_games, final_summaries = validate_final_data()
    dqn_runs = [load_experiment(source) for source in DQN_SOURCES]
    ga_runs = [load_experiment(source) for source in GA_SOURCES]
    make_figures(dqn_runs, ga_runs, final_games, final_summaries)
    markdown = build_report_markdown(
        dqn_runs, ga_runs, final_games, final_summaries
    )
    MARKDOWN_PATH.write_text(markdown, encoding="utf-8")
    render_pdf(markdown)
    print(f"Markdown report: {MARKDOWN_PATH}")
    print(f"PDF report: {PDF_PATH}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
