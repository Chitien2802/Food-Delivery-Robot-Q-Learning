# Food Delivery Robot Navigation with Dynamic Obstacle Avoidance Based on Q-Learning

Term project for the Reinforcement Learning course (AI in Construction, Myongji University), by **Nguyen Chi Tien**.

A delivery robot in a 16×16 restaurant learns to carry food from the kitchen to a customer table while other robots move around at random. The project is built step by step:

1. Static environment
2. Tabular Q-Learning
3. Dynamic robots
4. Compact local state
5. Hybrid BFS replanning + safety check + Q-Learning
6. Four customer tables

![Final demo](results/my%20delivery%20second%204%20customer/four_customers/demo_final.png)

---

## Table of contents

1. [Environment](#1-environment)
2. [Installation](#2-installation)
3. [Repository layout](#3-repository-layout)
4. [Code in step order](#4-code-in-step-order)
5. [Usage: step-by-step commands](#5-usage-step-by-step-commands)
6. [Training results](#6-training-results)
7. [Tests](#7-tests)
8. [Videos and presentation](#8-videos-and-presentation)
9. [Limitations](#9-limitations)

---

## 1. Environment

| Item | Value |
|---|---|
| Map | 16×16 restaurant grid (MiniGrid), walls and tables as static obstacles |
| Agent | 1 delivery robot, starts at the kitchen with the dish loaded |
| Actions | 4 moves: up, down, left, right (no WAIT) |
| Dynamic obstacles | 1–5 other robots, random start and random move every step |
| Episode end | delivery, dynamic collision, or 300 steps |

**Reward**

| Event | Reward |
|---|---:|
| Delivered to the correct table | **+100** |
| Hit a static obstacle (wall/table) | −10 |
| Hit a dynamic robot (episode ends) | −20 |
| Move off the map | −5 |
| Each normal step | −1 |

**Q-Learning hyper-parameters**

| Parameter | Static map (Step 2) | Dynamic map (Steps 3–6) |
|---|---|---|
| Learning rate α | 0.2 | 0.2 |
| Discount γ | 0.99 | 0.99 |
| ε-greedy | 1.0 → 0.05, decay 0.995 | 1.0 → 0.05, decay 0.9997 |
| Max steps per episode | 300 | 300 |
| Training episodes | 5,000 | 20,000 |
| Training seed | 42 | 42 (plus 43 and 44 in Step 4) |
| Evaluation | ε = 0, 100 episodes | ε = 0, 200–500 episodes, unseen seeds from 1,000,042 |

---

## 2. Installation

Requirements: Python 3.10 and Windows, Linux or macOS. Use Anaconda/Miniconda or a plain venv.

```bash
# 1) Clone
git clone https://github.com/Chitien2802/Food-Delivery-Robot-Q-Learning.git
cd Food-Delivery-Robot-Q-Learning

# 2) Create the environment
conda create -n restaurant-rl python=3.10 -y
conda activate restaurant-rl

# 3) Install dependencies
pip install minigrid pygame numpy matplotlib
```

Without conda:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install minigrid pygame numpy matplotlib
```

Check the installation:

```bash
python -m unittest discover -s tests -v
```

Run every command below from the repository root, so that `restaurant_delivery` is importable as a module.

> **Important:** the default `--output`, `--prior` and `--model` paths in the code point to the author's machine (`D:\4 semester\RL\output\...`). Always pass these options explicitly, as in the commands below.

---

## 3. Repository layout

```text
Food-Delivery-Robot-Q-Learning/
├── restaurant_delivery/      # all source code (Python package)
├── tests/                    # unit tests (unittest)
├── results/                  # trained models, CSV logs, plots, reports
│   ├── my_first_training/                    # Step 2: static Q-Learning
│   ├── restaurant_delivery 20000 espisode/   # Step 3: 1–2 dynamic robots
│   ├── my restaurant_delivery/               # Steps 3–4: 3/4/5 robots, local vs full state
│   ├── my delivery second 4 customer/        # Step 5: hybrid planner + Q
│   │   └── four_customers/                   # Step 6: four customer tables
│   └── train with 100 espisode/              # early warm-up experiment (not part of the pipeline)
├── docs/                     # detailed notes for each step (Vietnamese)
├── videos/                   # demo recordings
├── presentation/             # final presentation (.pptx)
└── run_restaurant.cmd        # Windows shortcut: activates env and opens the demo
```

---

## 4. Code in step order

| Step | Module (`restaurant_delivery/`) | Purpose |
|---|---|---|
| **1. Environment** | `environment.py` | 16×16 restaurant map, kitchen, customer, rewards, static obstacles |
| | `demo.py` | Entry point: manual play, BFS demo, learned-policy demo |
| | `demo_ui.py` | Pygame window, popups, score board |
| **2. Static Q-Learning** | `q_learning.py` | Tabular Q-Learning agent (ε-greedy, save/load `.npz`) |
| | `train.py` | Trains on the static map, then evaluates and plots |
| **3. Dynamic robots** | `dynamic_environment.py` | Adds 1–5 randomly moving robots, dynamic collision (−20) |
| | `dynamic_q_learning.py` | Q-Learning with full state or local state `(x, y, mask8)` |
| | `dynamic.py` | CLI: train / evaluate / demo for N robots (`--encoding full` or `local`) |
| | `compare_dynamic.py` | Compares runs with different numbers of robots |
| **4. Local state** | `compare_encodings.py` | Full state vs local state over seeds 42/43/44 |
| **5. Hybrid replanning** | `replanning.py` | BFS replanning every step + one-step safety check |
| | `delivery_second.py` | Hybrid agent: planner + safety + Q-Learning ranks the safe moves |
| | `verify_second.py` | Scenario check: a robot blocks the path in front |
| **6. Four customers** | `customer_environment.py` | Four tables C1–C4, one active order per trip |
| | `customer_agent.py` | Q-state `(x, y, customer_id, mask8)` |
| | `four_customers.py` | Train / evaluate / 20-trip demo across four tables |

**Local state encoding (Step 4 onward).** The key is `(agent_x, agent_y, mask8)`. `mask8` is an 8-bit mask of dynamic robots in the 8 neighbouring cells, bit order NW, N, NE, W, E, SW, S, SE (0–255). Distant robots and robot IDs are not encoded, so the Q-table stays small (about 2,000 states instead of about 570,000).

**Hybrid controller (Step 5).** Each step it does the following:

1. Treat cells occupied by robots as blocked and replan a BFS path.
2. Prefer directions that none of the other robots can reach in one move.
3. Among those, take the moves with the shortest snapshot distance.
4. Q-Learning chooses among the remaining admissible moves.

The Q update uses the real reward only (no shaping).

---

## 5. Usage: step-by-step commands

The commands save into a new folder `runs/` so they never overwrite the published `results/`. On Windows CMD, put each command on one line instead of using `\` line breaks.

### Step 1: environment and manual demo

```bash
python -m restaurant_delivery.demo                         # manual play: arrows/WASD, R reset, Esc quit
python -m restaurant_delivery.demo --mode bfs --output runs/bfs   # shortest path by BFS
python -m restaurant_delivery.demo --mode bfs --headless --output runs/bfs
```

On Windows, `run_restaurant.cmd` activates `restaurant-rl` and opens the demo.

### Step 2: train Q-Learning on the static map

```bash
python -m restaurant_delivery.train --episodes 5000 --seed 42 --output runs/static
python -m restaurant_delivery.demo --mode learned --model runs/static/q_table.npz --output runs/static
```

Output: `q_table.npz/.csv`, `visit_counts.npy`, `training.csv`, `evaluation.csv/.json`, `config.json`, and the plots `learning_reward.png`, `learning_success_rate.png`, `learning_steps.png`.

### Step 3: dynamic robots (full state)

The static Q-table is used as the starting point (`--prior`).

```bash
# Train with 1, 2, 3, 4 or 5 random robots
python -m restaurant_delivery.dynamic --robots 3 --episodes 20000 --eval-episodes 500 \
    --prior results/my_first_training/q_table.npz --output runs/robots_3_seed_42

# Evaluate a saved model on unseen seeds
python -m restaurant_delivery.dynamic --mode evaluate --robots 3 --eval-episodes 500 \
    --model runs/robots_3_seed_42/dynamic_q_table.npz --output runs/robots_3_eval

# Watch the policy (R = new episode, Esc = quit)
python -m restaurant_delivery.dynamic --mode demo --robots 3 \
    --model runs/robots_3_seed_42/dynamic_q_table.npz --output runs/robots_3_seed_42

# Compare 3 / 4 / 5 robots (expects runs/robots_N_seed_42 folders)
python -m restaurant_delivery.compare_dynamic --root runs --robots 3 4 5
```

### Step 4: local state `(x, y, mask8)`

```bash
python -m restaurant_delivery.dynamic --encoding local --robots 3 --episodes 20000 \
    --eval-episodes 500 --seed 42 --eval-seed 1000042 \
    --prior results/my_first_training/q_table.npz --output runs/local_robots_3_seed_42
# repeat with --seed 43 and --seed 44 (output local_robots_3_seed_43/44), then:
python -m restaurant_delivery.compare_encodings --root runs --seeds 42 43 44 --robots 3
```

### Step 5: hybrid replanning + safety + Q-Learning

```bash
python -m restaurant_delivery.delivery_second --mode train --robots 3 --episodes 20000 \
    --prior results/my_first_training/q_table.npz --output runs/delivery_second
python -m restaurant_delivery.delivery_second --mode evaluate --eval-episodes 500 --output runs/delivery_second
python -m restaurant_delivery.delivery_second --mode demo --demo-episodes 20 --output runs/delivery_second
python -m restaurant_delivery.verify_second --output runs/delivery_second   # front-blocked scenario
```

To run the published model without training:

```bash
python -m restaurant_delivery.delivery_second --mode demo \
    --model "results/my delivery second 4 customer/hybrid_q_table.npz" --output runs/demo_second
```

### Step 6: four customer tables (C1–C4)

```bash
# Demo 20 trips with the published model (Space = pause, Esc = save & quit)
python -m restaurant_delivery.four_customers --mode demo \
    --model "results/my delivery second 4 customer/four_customers/four_customer_q_table.npz" \
    --output runs/four_customers_demo

# Train from scratch, then evaluate
python -m restaurant_delivery.four_customers --mode train --episodes 20000 --output runs/four_customers
python -m restaurant_delivery.four_customers --mode evaluate --eval-episodes 500 --output runs/four_customers
```

Common options: `--seed`, `--eval-seed`, `--max-steps 300`, `--fps 6`, `--pause-seconds 1.5`, `--headless` (no window, used for automatic checks).

---

## 6. Training results

All evaluations use a greedy policy (ε = 0), make no Q updates, and run on environment seeds that were not used in training.

### Step 2: static map (5,000 episodes)

Evaluation over 100 episodes:

| Success | Mean steps | BFS shortest path | Mean return | Collisions |
|---:|---:|---:|---:|---:|
| **100%** | **26.0** | 26 | 75.0 | 0 |

The agent found the optimal 26-step path. Training curves:

| Reward | Success rate | Steps |
|---|---|---|
| ![](results/my_first_training/learning_reward.png) | ![](results/my_first_training/learning_success_rate.png) | ![](results/my_first_training/learning_steps.png) |

Folder: [`results/my_first_training`](results/my_first_training)

### Step 3: dynamic robots, full state (20,000 episodes, seed 42)

"Baseline" means the static policy that ignores the moving robots, run on the same seeds.

| Dynamic robots | Eval episodes | Baseline success | After training | Dynamic collision | Unseen states at eval |
|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 83.0% | **99.5%** | 0.5% | 0% |
| 2 | 200 | 69.0% | 71.5% | 28.5% | 48.3% |
| 3 | 500 | 58.8% | 58.6% | 41.4% | 99.5% |
| 4 | 500 | 49.2% | 49.2% | 50.8% | 100% |
| 5 | 500 | 42.0% | 42.0% | 58.0% | 100% |

**Finding:** a full state stores every robot position, so the state space explodes (about 25k states with 1 robot, 477k with 2, 570k with 3). From 3 robots up, almost every state seen at evaluation was never visited in training, so the agent falls back to the static policy and learns nothing useful.

| 3 / 4 / 5 robots: success rate | Reward |
|---|---|
| ![](results/my%20restaurant_delivery/comparison_3_4_5/compare_success_rate.png) | ![](results/my%20restaurant_delivery/comparison_3_4_5/compare_reward.png) |

Folders:

- [`restaurant_delivery 20000 espisode/dynamic`](results/restaurant_delivery%2020000%20espisode/dynamic): 1–2 robots
- [`my restaurant_delivery/robots_*`](results/my%20restaurant_delivery) and [`comparison_3_4_5`](results/my%20restaurant_delivery/comparison_3_4_5): 3–5 robots

### Step 4: local state vs full state (3 robots, seeds 42/43/44)

| Encoding | Seed | Success | Dynamic collision | Steps (success) | Unseen states | Q-table states |
|---|---:|---:|---:|---:|---:|---:|
| full | 42 | 58.6% | 41.4% | 26.00 | 99.54% | 569,628 |
| full | 43 | 58.8% | 41.2% | 26.00 | 99.64% | 565,242 |
| full | 44 | 58.6% | 41.4% | 26.00 | 99.51% | 567,996 |
| **local** | 42 | **80.0%** | 19.8% | 34.79 | 0.08% | 2,048 |
| **local** | 43 | **74.0%** | 21.8% | 48.00 | 0.04% | 2,057 |
| **local** | 44 | **78.8%** | 21.2% | 33.81 | 0.06% | 2,073 |

**Finding:** the local key `(x, y, mask8)` shrinks the Q-table by about 280× and nearly every evaluation state has been learned. Success rises from about 59% to about 78% (mean over 3 seeds), but 20% of episodes still end in a collision: Q-learning alone does not avoid moving robots reliably.

| Success rate | Steps |
|---|---|
| ![](results/my%20restaurant_delivery/comparison_local_full_3robots/compare_success_rate.png) | ![](results/my%20restaurant_delivery/comparison_local_full_3robots/compare_steps.png) |

Folder: [`comparison_local_full_3robots`](results/my%20restaurant_delivery/comparison_local_full_3robots)

### Step 5: hybrid replanning + safety + Q-Learning (3 robots, 20,000 episodes)

Evaluation over 500 episodes on seeds 1,000,042–1,000,541:

| Policy | Success | Dynamic collision | Mean steps (success) | Mean reward |
|---|---:|---:|---:|---:|
| **Hybrid (planner + safety + Q)** | **494/500 (98.8%)** | 6/500 (1.2%) | 28.14 | 71.58 |
| Same planner, without Q ranking | 492/500 (98.4%) | 8/500 (1.6%) | 28.75 | 70.59 |
| Local Q-only (Step 4, seed 42) | 400/500 (80.0%) | 99/500 (19.8%) | 34.79 | 42.37 |
| Static Q, no avoidance | 294/500 (58.8%) | 206/500 (41.2%) | 26.00 | 31.02 |

- The hybrid has no timeouts and no static collisions.
- All 6 collisions happened at steps where no move was certified safe (`minimum_risk`).

| Success rate | Steps |
|---|---|
| ![](results/my%20delivery%20second%204%20customer/learning_success_rate.png) | ![](results/my%20delivery%20second%204%20customer/learning_steps.png) |

Front-robot test (a robot blocks the path, before → after replanning):

| Before | After |
|---|---|
| ![](results/my%20delivery%20second%204%20customer/front_blocked_before.png) | ![](results/my%20delivery%20second%204%20customer/front_blocked_after.png) |

Folder: [`my delivery second 4 customer`](results/my%20delivery%20second%204%20customer)

### Step 6: four customer tables (3 robots, 20,000 episodes, 5,000 per table)

Tables: C1 (5,3), C2 (9,3), C3 (5,8), C4 (13,8). Evaluation over 500 episodes, 125 per table:

| Table | Success | Rate | Mean steps (success) | Dynamic collisions |
|---|---:|---:|---:|---:|
| C1 | 123/125 | 98.4% | 7.33 | 2 |
| C2 | 124/125 | 99.2% | 12.58 | 1 |
| C3 | 125/125 | 100% | 12.34 | 0 |
| C4 | 122/125 | 97.6% | 21.11 | 3 |
| **Total** | **494/500** | **98.8%** | – | 6 |

- Planner-only reached 495/500 (99.0%).
- The 20-trip demo with seed 42 delivered 20/20, 5 trips per table, in a balanced random order.

| Layout | Final demo |
|---|---|
| ![](results/my%20delivery%20second%204%20customer/four_customers/four_customer_layout.png) | ![](results/my%20delivery%20second%204%20customer/four_customers/demo_final.png) |

Folder: [`four_customers`](results/my%20delivery%20second%204%20customer/four_customers)

### Summary across steps (3 dynamic robots, 500 evaluation episodes)

| Method | Success |
|---|---:|
| Static Q (ignores robots) | 58.8% |
| Full-state Q-Learning | 58.6% |
| Local-state Q-Learning (seed 42) | 80.0% |
| **Hybrid BFS + safety + Q-Learning** | **98.8%** |

---

## 7. Tests

```bash
python -m unittest discover -s tests -v
```

| Test file | Covers |
|---|---|
| `test_restaurant.py` | map, rewards, termination |
| `test_q_learning.py` | Q update, ε-greedy, save/load |
| `test_dynamic.py` | random robots, dynamic collision |
| `test_local_state.py` | `mask8` encoding |
| `test_replanning.py` | BFS replanning, safety check, front-blocked case |
| `test_customers.py` | four tables, active goal, balanced 20-trip order |
| `test_auto_demo.py` | headless automatic demo |

---

## 8. Videos and presentation

- [`videos/RL_Project_one table.mp4`](videos/RL_Project_one%20table.mp4): delivery to one table with dynamic robots
- [`videos/Multiple table.mp4`](videos/Multiple%20table.mp4): 20 trips across four tables
- [`presentation/Project_Final Presentation_Nguyen_Chi_Tien.pptx`](presentation/Project_Final%20Presentation_Nguyen_Chi_Tien.pptx)
- `docs/`: detailed notes for each step (Vietnamese)

---

## 9. Limitations

- The hybrid's success comes mainly from BFS replanning and the safety check. Hybrid and planner-only differ by only 2/500 episodes, so the extra value of Q-Learning is not statistically demonstrated.
- The local state is not Markov: robots outside the 8 neighbouring cells are invisible to the Q-table.
- Most results come from a single training seed. Only Step 4 uses 3 seeds.
- Random robots cannot be avoided in every case. When no move is safe, collisions still happen.
- The map and table positions are fixed. Generalisation to unseen maps was not tested.
- Six very large `q_table.csv` files (full-state runs) are excluded because of GitHub's file-size limit. The `.npz` models and all reports are included.
- `results/train with 100 espisode/` is an early warm-up Q-Learning experiment on a traffic-intersection simulation. It is kept for reference only and is not part of the delivery pipeline.
