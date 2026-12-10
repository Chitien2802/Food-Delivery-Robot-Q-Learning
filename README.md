# Food Delivery Robot Navigation with Dynamic Obstacle Avoidance Based on Q-Learning

Term project for the Reinforcement Learning course (AI in Construction, Myongji University), by Nguyen Chi Tien.

A delivery robot must carry food from the kitchen to a customer table in a 16x16 restaurant grid world
(built on [MiniGrid](https://github.com/Farama-Foundation/Minigrid)) while avoiding tables, plants and
other robots that move randomly. The project grows step by step from tabular Q-Learning on a static map to a
hybrid controller that replans around moving robots.

Final presentation: [`presentation/Project_Final Presentation_Nguyen_Chi_Tien.pptx`](presentation/)
Demo videos: [`videos/`](videos/)

## Environment

| | |
|---|---|
| Map | 16x16 restaurant (14x14 interior): kitchen K at (1,1), customer G at (14,14), tables, plants, walls |
| Actions | 4 moves: UP, DOWN, LEFT, RIGHT |
| Rewards | delivery +100, hit static obstacle -10, hit a moving robot -20 (episode ends), off map -5, normal step -1 |
| Episode | max 300 steps; success and dynamic collision terminate, time-out truncates |
| Dynamic obstacles | 1 to 5 robots that move randomly to a free neighbour cell or stay |

## Development steps

1. **Static map, tabular Q-Learning** with epsilon-greedy (alpha 0.2, gamma 0.99, epsilon 1 → 0.05).
2. **Random robots (1-5)**: full state (agent + robot positions), sparse Q-table, optional transfer from the
   static Q-table.
3. **Local state** (agent position + 8-neighbour occupancy mask) so the Q-table does not explode with the
   number of robots.
4. **Delivery second, hybrid controller**: every step it replans with BFS around the cells currently occupied,
   keeps only moves that no robot can reach next step, and lets Q-Learning rank the remaining moves.
5. **Four customers**: several delivery targets.

## Main result (500 evaluation episodes, 3 random robots, epsilon = 0)

| Policy | Success | Dynamic collision | Mean steps (success) |
|---|---:|---:|---:|
| Hybrid (replanning + safety check + Q-Learning) | **98.8%** | 1.2% | 28.1 |
| Same planner without Q ranking | 98.4% | 1.6% | 28.8 |
| Local-state Q-Learning only | 80.0% | 19.8% | 34.8 |
| Static-map Q-table, no dynamic avoidance | 58.8% | 41.2% | 26.0 |

Replanning with a one-step safety check is what removes most collisions; the Q-Learning ranking adds a
small, not statistically established improvement. Details and limitations:
[`results/my delivery second 4 customer/RESULTS.md`](results/my%20delivery%20second%204%20customer/RESULTS.md).

## Repository layout

```
restaurant_delivery/   environment, Q-Learning, dynamic robots, replanning, demos (python -m restaurant_delivery.<module>)
tests/                 unit tests (python -m unittest discover -s tests -v)
docs/                  step-by-step notes for each stage (Vietnamese)
results/               training curves, evaluations, trajectories, trained Q-tables (.npz)
videos/                demo recordings
presentation/          final presentation slides
run_restaurant.cmd     launches the interactive demo
```

## Run

```bat
conda create -n restaurant-rl python=3.10
conda activate restaurant-rl
pip install minigrid numpy matplotlib

python -m restaurant_delivery.demo                      # interactive demo (arrows/WASD, R = reset, Esc = quit)
python -m restaurant_delivery.train --episodes 5000 --seed 42 --output results/static
python -m restaurant_delivery.dynamic --robots 1 --episodes 20000 --output results/dynamic_1
python -m unittest discover -s tests -v
```

Default output folders in the code point to the author's local drive (`D:\4 semester\RL\output\...`);
pass `--output <folder>` to write elsewhere.

Note: the full CSV dumps of the large dynamic Q-tables (40-53 MB each) are not included; the same tables are
stored compactly as `dynamic_q_table.npz` in each run folder.
