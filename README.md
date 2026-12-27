# Don't Bite Yourself — Snake AI Course Project

**Course:** Introduction to Artificial Intelligence  
**Project:** Option 2 — AI application, technical solution, and experiments  


## 1. Project overview

This project teaches artificial agents to play Snake on a 20 × 20 board. The agent observes a compact numerical description of the game and chooses one of three relative actions at every step: go straight, turn left, or turn right. Its objective is to eat as much food as possible without hitting a wall or its own growing body.

The project compares two course-related AI approaches:

1. **Deep Q-Learning (DQN):** learns action values from individual environment transitions using a neural network, experience replay, target-network updates, and gradient-based optimization.
2. **Genetic algorithm (GA):** evolves the weights of the same neural-network architecture using tournament selection, uniform crossover, Gaussian mutation, and elitism.

The experiments investigate four questions:

- Can learned agents outperform random and safe-random baselines?
- Does adding reachable free-space information improve DQN performance?
- How do the optimizer and learning rate affect DQN training?
- Does a larger training budget improve GA performance?

The final report is located at:

```text
docs/
```

For submission, save the report as `final_report.pdf` and place it with the code in a compressed archive named `snake-ai-course-project.zip`.

## 2. Main results

Each learned configuration was trained with five training seeds. The best checkpoint for each seed was selected using 20 evaluation games and then tested on 100 reserved environment seeds. Consequently, every row for a learned method represents 500 final-test games.

The two non-learning baselines were also evaluated with five policy seeds on the same 100 environment seeds.

| Method | Mean food score ± SD across seed means | Mean survival steps ± SD | Wall | Self | Timeout | Win |
|---|---:|---:|---:|---:|---:|---:|
| DQN, free-space state, Adam | 98.12 ± 5.19 | 2598.4 ± 301.5 | 19 | 478 | 3 | 0 |
| DQN, free-space state, SGD 0.01 | 94.13 ± 3.51 | 2585.8 ± 120.1 | 73 | 412 | 15 | 0 |
| DQN, basic state, Adam | 35.04 ± 4.01 | 562.6 ± 80.1 | 18 | 482 | 0 | 0 |
| GA, 6M training steps | 33.04 ± 4.06 | 1277.8 ± 164.7 | 54 | 412 | 34 | 0 |
| GA, 3M training steps | 25.74 ± 9.75 | 1203.3 ± 381.5 | 30 | 371 | 99 | 0 |
| Safe-random baseline | 0.67 ± 0.10 | 426.5 ± 16.7 | 14 | 11 | 475 | 0 |
| Random baseline | 0.11 ± 0.03 | 66.1 ± 2.9 | 499 | 1 | 0 | 0 |

The clearest result is the effect of state information: adding three reachable free-space features increased the DQN score from **35.04** to **98.12** under the tested Adam settings. Self-collision remained the dominant failure mode for all learned agents. No agent filled the board.

These values are reproduced from `results/final_test_20000_20099_20261226/summary.csv`. Standard deviations are population standard deviations across the five seed means, not across individual games. No statistical significance claim is made.

## 3. Repository structure

```text
.
├── docs/
│   ├── final_report.pdf                      # Final experiment report
│   ├── dqn_gameplay_screenshot.png          # Illustrative viewer screenshot
│   └── build_expanded_report.py             # Report-generation source
├── results/                                  # Training and evaluation artifacts
├── snake_game/
│   ├── __init__.py                           # Public environment interfaces
│   ├── agent_api.py                          # Shared policy and episode API
│   ├── benchmark.py                          # Headless environment benchmark
│   ├── config.py                             # Validated game configuration
│   ├── dqn.py                                # Q-network, policy, and TD targets
│   ├── dqn_training.py                       # DQN training and evaluation
│   ├── environment.py                        # Snake rules and state generation
│   ├── final_test.py                         # Reserved final-test evaluation
│   ├── ga_training.py                        # Genetic-algorithm training
│   ├── policies.py                           # Random and safe-random agents
│   ├── replay_buffer.py                      # Uniform experience replay
│   ├── runner.py                             # Reproducible baseline CSV runner
│   └── viewer.py                             # Optional Pygame visualization
├── tests/                                    # Automated unit and integration tests
├── .gitignore
├── pyproject.toml                            # Package and dependency metadata
├── spec.md                                   # Original Stage 1 design specification
└── README.md
```

`spec.md` documents the original environment-and-baseline stage. The current project extends that stage with free-space features, DQN training, GA training, final evaluation, and the experiment report.

## 4. Requirements and installation

### 4.1 Software requirements

- Python 3.10 or newer
- NumPy 1.24 or newer
- PyTorch 2.0 or newer for DQN and GA training/evaluation
- Pygame 2.5 or newer for the optional graphical viewer
- pytest 7 or newer for automated tests

The headless environment and baseline runner require only NumPy. PyTorch and Pygame are imported only by the components that need them.

### 4.2 Create and activate a virtual environment

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4.3 Install the project

Install everything needed for training, visualization, and testing:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dqn,viewer,test]"
```

For only the headless environment and baselines:

```bash
python -m pip install -e .
```

For individual optional components:

```bash
python -m pip install -e ".[dqn]"
python -m pip install -e ".[viewer]"
python -m pip install -e ".[test]"
```

Run all commands from the repository root unless stated otherwise.

## 5. Game rules and environment

### 5.1 Board and actions

- Board size: 20 × 20 cells by default; configurable through `GameConfig`.
- Initial snake: length 3, heading right.
- Actions: `0` straight, `1` left, `2` right.
- Direct reversal is not available as an action.
- Food is sampled uniformly from empty cells.
- Entering the current tail cell is legal when the tail moves away, but illegal when eating causes the tail to remain.

### 5.2 Rewards and episode endings

| Event | Reward or outcome |
|---|---|
| Food eaten | +10, snake grows, score increases by 1 |
| Wall or self-collision | −10 and termination |
| Ordinary non-food step | 0 |
| No-food timeout | Truncation without death penalty |
| Board filled | Win and termination |

The no-food timeout is:

```text
min(100 × current snake length, 400) consecutive steps without food
```

A timeout is an artificial cutoff rather than a true terminal state. DQN therefore bootstraps through timeouts but not through wall collisions, self-collisions, or wins.

### 5.3 State representations

**Basic state — 11 values**

1. Three binary danger values: straight, left, right.
2. Four binary heading values: up, down, left, right.
3. Four binary food-direction values: up, down, left, right relative to the head.

**Free-space state — 14 values**

The free-space representation appends one value for each possible action. For each action, the environment simulates the immediate move, uses flood fill to count empty cells reachable from the new head, and divides that count by the total number of empty cells.

- A deadly move receives 0.
- A board-filling move receives 1.
- The feature describes reachable space immediately after one move; it is not a multi-step plan.

## 6. AI methods

### 6.1 Deep Q-Network

The network contains:

```text
11 or 14 inputs → 64 ReLU hidden units → 3 action-value outputs
```

DQN learns the long-term value `Q(s, a)` of each action. Its target is the observed reward plus the discounted maximum next-state action value predicted by the target network, with the future term removed for true terminal transitions.

Default DQN settings:

| Parameter | Value |
|---|---|
| Optimizers compared | Adam 0.001; SGD 0.001 and 0.01 |
| Discount factor | 0.95 |
| Loss | Huber / smooth L1 |
| Replay capacity | 50,000 transitions |
| Batch size | 64 |
| Updates begin | After 1,000 environment steps |
| Target-network copy | Every 1,000 environment steps |
| Exploration | ε from 1.0 to 0.05 over 50,000 steps |
| Training budget | 200,000 environment steps per seed |
| Evaluation | Every 10,000 steps on 20 evaluation games |
| Final inference | Greedy, ε = 0 |

### 6.2 Genetic algorithm

The GA optimizes all **1,155 weights and biases** of the 14–64–3 network directly. It does not use backpropagation.

| Parameter | Value |
|---|---|
| Population size | 50 |
| Games per individual | 3 |
| Fitness | Mean food score; survival steps break ties |
| Parent selection | Tournament of size 3 |
| Crossover | Uniform |
| Mutation | Gaussian, probability 0.01, standard deviation 0.1 |
| Elites copied unchanged | 2 |
| Training game limit | 1,000 steps, in addition to the environment timeout |
| Training budgets compared | 3,000,000 and 6,000,000 steps per seed |

All individuals in one generation play the same three games. Environment seeds change between generations. The GA-only 1,000-step training cap is distinct from the no-food timeout and was not applied during final testing.

### 6.3 Baselines

- **Random:** chooses uniformly among all three actions.
- **Safe-random:** removes immediately deadly actions and chooses uniformly among the remaining actions. If no action is safe, it chooses among all three actions and the environment records the resulting collision.

## 7. Reproducing the experiments

### 7.1 Output safety

Training and evaluation outputs are designed not to be overwritten. If an output file or directory already exists, use a new output path. The directory names below ending in `_reproduction` are examples; the original result folders contain the artifacts used in the report.

A full reproduction is computationally expensive. The complete study contains **49,000,000 training environment steps**, excluding evaluation games. Test the pipeline with smaller budgets before starting full runs.

### 7.2 Train basic-state DQN with Adam

```bash
python -m snake_game.dqn_training \
  --steps 200000 \
  --seeds 0 1 2 3 4 \
  --device cpu \
  --feature-mode basic \
  --optimizer adam \
  --learning-rate 0.001 \
  --output-dir results/dqn_basic_reproduction
```

### 7.3 Train free-space DQN with Adam

```bash
python -m snake_game.dqn_training \
  --steps 200000 \
  --seeds 0 1 2 3 4 \
  --device cpu \
  --feature-mode free_space \
  --optimizer adam \
  --learning-rate 0.001 \
  --output-dir results/dqn_free_space_adam_reproduction
```

### 7.4 Compare SGD learning rates

SGD with learning rate 0.01:

```bash
python -m snake_game.dqn_training \
  --steps 200000 \
  --seeds 0 1 2 3 4 \
  --device cpu \
  --feature-mode free_space \
  --optimizer sgd \
  --learning-rate 0.01 \
  --output-dir results/dqn_free_space_sgd_0.01_reproduction
```

SGD with learning rate 0.001:

```bash
python -m snake_game.dqn_training \
  --steps 200000 \
  --seeds 0 1 2 3 4 \
  --device cpu \
  --feature-mode free_space \
  --optimizer sgd \
  --learning-rate 0.001 \
  --output-dir results/dqn_free_space_sgd_0.001_reproduction
```

Use separate output directories because checkpoint metadata and evaluation logs differ between configurations.

### 7.5 Train the genetic algorithm

Three-million-step budget per seed:

```bash
python -m snake_game.ga_training \
  --steps 3000000 \
  --seeds 0 1 2 3 4 \
  --population-size 50 \
  --games-per-individual 3 \
  --mutation-rate 0.01 \
  --mutation-sd 0.1 \
  --output-dir results/ga_3m_reproduction
```

Six-million-step budget per seed:

```bash
python -m snake_game.ga_training \
  --steps 6000000 \
  --seeds 0 1 2 3 4 \
  --population-size 50 \
  --games-per-individual 3 \
  --mutation-rate 0.01 \
  --mutation-sd 0.1 \
  --output-dir results/ga_6m_reproduction
```

For a quick pipeline check, use `--generations 1` instead of `--steps`; this is not equivalent to the reported experiment.

### 7.6 Run the reserved final evaluation

```bash
python -m snake_game.final_test \
  --output-dir results/final_test_reproduction
```

The final-test script loads five `best.pt` checkpoints for each method, evaluates them greedily on environment seeds `20000–20099`, and evaluates both baselines with five policy seeds. It performs no training.

**Important:** `MODEL_SOURCES` in `snake_game/final_test.py` points to the original report result directories. To evaluate newly trained reproduction checkpoints, update those source paths or call `run_final_evaluation()` with a custom `sources` sequence. Do not overwrite the original result artifacts.

Original report result directories:

| Result group | Directory |
|---|---|
| Final test | `results/final_test_20000_20099_20261226` |
| DQN basic | `results/dqn_full_cpu_user_20261223` |
| DQN free-space, Adam | `results/dqn_free_space_full_manual_20261223` |
| DQN free-space, SGD 0.01 | `results/dqn_free_space_sgd_lr0.01` |
| DQN free-space, SGD 0.001 | `results/dqn_free_space_sgd_lr0.001` |
| GA, 3M steps | `results/ga_free_space` |
| GA, 6M steps | `results/ga_free_space_6m` |

## 8. Run the baselines and viewer

### 8.1 Random baseline

```bash
python -m snake_game.runner \
  --policy random \
  --episodes 100 \
  --seed 0 \
  --output results/random_example.csv
```

### 8.2 Safe-random baseline

```bash
python -m snake_game.runner \
  --policy safe-random \
  --episodes 100 \
  --seed 0 \
  --output results/safe_random_example.csv
```

The runner also accepts `--width`, `--height`, `--food-reward`, `--death-reward`, and `--step-reward`.

Each CSV row includes the environment and policy seeds, game configuration, score, food count, cumulative return, survival steps, final length, end reason, no-safe-action diagnostics, elapsed time, and the complete action log for replay.

### 8.3 View a trained agent

```bash
python -m snake_game.viewer \
  --mode agent \
  --checkpoint results/dqn_free_space_full_manual_20261223/seed_0/best.pt \
  --seed 0 \
  --fps 10
```

The viewer reads the feature mode and input size from the checkpoint. It uses greedy inference on CPU.

### 8.4 View a baseline

```bash
python -m snake_game.viewer \
  --mode baseline \
  --policy safe-random \
  --seed 0 \
  --fps 10
```

Viewer controls:

- **R:** restart after an episode ends.
- **Q** or **Escape:** quit.
- Closing the window also quits.

The viewer is for observing trained or baseline policies; it does not provide manual Snake controls.

## 9. Tests and benchmark

Run the complete automated test suite:

```bash
python -m pytest
```

Run a focused environment test module:

```bash
python -m pytest tests/test_environment.py
```

Measure headless environment throughput:

```bash
python -m snake_game.benchmark --steps 100000 --seed 0
```

The benchmark reports elapsed time and environment steps per second. It is an environment-speed check, not a controlled comparison of DQN and GA training speed.

## 10. Reproducibility and experimental design

- Training seeds: `0–4`.
- Evaluation environment seeds: `10000–10019`.
- Reserved final-test environment seeds: `20000–20099`.
- Training seed derivation excludes the reserved evaluation and final-test ranges.
- DQN checkpoints are evaluated every 10,000 steps.
- GA evaluation occurs at 20 step-budget targets on completed-generation boundaries.
- The checkpoint with the best evaluation score is selected for each training seed.
- Final-test games are run only after model selection.
- The same final environment seeds are shared across methods.
- Random-policy randomness and environment randomness use separate seeded streams.
- Checkpoints store model weights, feature mode, input size, training seed, training step, and evaluation score.

## 11. Understanding the output files

Typical DQN seed directory:

```text
seed_0/
├── best.pt                 # Best evaluation checkpoint
├── latest.pt               # Most recent evaluation checkpoint
├── evaluation.csv          # Per-checkpoint evaluation games
├── settings.json           # Seeds, parameters, and recorded timings
├── training_episodes.csv   # Training episode outcomes
└── training_seeds.csv      # Environment seed derivation records
```

Typical GA seed directory:

```text
seed_0/
├── best.pt
├── evaluation.csv
├── generations.csv         # Per-generation fitness and timing
├── settings.json
├── training_games.csv      # Individual training-game records
└── training_seeds.csv
```

Final-test directory:

```text
final_test_*/
├── per_game_results.csv    # One row per final-test game
├── per_seed_summary.csv    # One summary per method and seed
├── summary.csv             # Aggregated method-level results
└── settings.json           # Final-test seeds and source directories
```

## 12. Limitations and possible improvements

Current limitations:

- Only five training seeds were used per configuration.
- Checkpoints were selected using the same 20 evaluation games used to follow training.
- Results apply to one board size, reward design, and network architecture.
- DQN and GA used different training budgets.
- Only GA training used the additional 1,000-step game cap.
- Discount, exploration, population-size, and mutation settings were not systematically varied.
- No tested agent filled the board.

Possible extensions:

1. Add tail-reachability features or multi-step planning.
2. Test a small step penalty to discourage circling.
3. Tune discount, exploration, mutation, and population parameters.
4. Use a board-image input with a convolutional neural network.
5. Use more training seeds and several independent test ranges.
6. Compare additional reinforcement-learning methods under matched compute budgets.

## 13. Troubleshooting

**`No module named torch`**  
Install the DQN extra:

```bash
python -m pip install -e ".[dqn]"
```

**`No module named pygame`**  
Install the viewer extra:

```bash
python -m pip install -e ".[viewer]"
```

**`No module named pytest`**  
Install the test extra:

```bash
python -m pip install -e ".[test]"
```

**`FileExistsError` for training or evaluation output**  
Choose a new output directory. Existing experiment outputs are intentionally protected from accidental overwriting.

**CUDA requested but unavailable**  
Use `--device cpu`. All reported experiments can run on CPU.

**Checkpoint feature-mode or input-size mismatch**  
Use an 11-input checkpoint with `basic` mode or a 14-input checkpoint with `free_space` mode. The viewer and final-test loader normally read this metadata automatically.

## 14. References

1. Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
2. Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*.
3. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.
4. Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
