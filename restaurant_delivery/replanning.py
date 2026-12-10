"""Snapshot replanning and one-step safety constraints; no future RNG access."""

from collections import deque

import numpy as np

from .dynamic_q_learning import DynamicQAgent
from .environment import DELTAS


class ReplanningController:
    """BFS chooses shortest routes on the CURRENT occupied grid.

    Prefer actions outside every obstacle robot's possible next cells. If no
    such action exists, choose minimum estimated collision risk, then shortest
    snapshot distance. Q-learning chooses among the remaining tied actions.
    Robot-robot conflict resolution is not sampled/predicted with an oracle.
    A guaranteed collision-free move need not exist with four move actions.
    """

    def __init__(self, env):
        self.goal = env.goal_pos
        self.robot_state_end = 2 + 2 * env.n_robots
        self.neighbors = {}
        for y, row in enumerate(env.layout):
            for x, symbol in enumerate(row):
                if symbol not in "#TP":
                    self.neighbors[x, y] = [
                        (a, (x + dx, y + dy)) for a, (dx, dy) in enumerate(DELTAS)
                        if 0 <= x + dx < 16 and 0 <= y + dy < 16
                        and env.layout[y + dy][x + dx] not in "#TP"
                    ]
        self.static_distance = self.distances(set())

    def distances(self, blocked):
        if self.goal in blocked:
            return {}
        distance, queue = {self.goal: 0}, deque([self.goal])
        while queue:
            pos = queue.popleft()
            for _, nxt in self.neighbors[pos]:
                if nxt not in blocked and nxt not in distance:
                    distance[nxt] = distance[pos] + 1
                    queue.append(nxt)
        return distance

    def decide(self, state):
        raw = tuple(int(x) for x in state)
        robot_state = raw[2:self.robot_state_end]
        pos, robots = raw[:2], list(zip(robot_state[::2], robot_state[1::2]))
        occupied = set(robots)
        options = self.neighbors.get(pos, [])
        open_options = [(a, target) for a, target in options if target not in occupied]
        # This fallback is needed when every neighboring free cell is occupied.
        # There is no invented WAIT action or silent episode termination.
        pool = open_options or options
        if not pool:
            pool = [(a, pos) for a in range(4)]
        reach = [set([robot] + [nxt for _, nxt in self.neighbors[robot]]) for robot in robots]
        risks = {}
        for action, target in pool:
            survival = 1.0
            for robot, reachable in zip(robots, reach):
                events = {target} if target in reachable else set()
                if target == robot and pos in reachable:
                    events.add(pos)  # Edge-swap collision.
                survival *= 1 - len(events) / len(reachable)
            risks[action] = 1 - survival
        minimum = min(risks.values())
        pool = [(a, target) for a, target in pool if abs(risks[a] - minimum) < 1e-12]
        distances = self.distances(occupied)
        finite = [(a, target) for a, target in pool if target in distances]
        used_static_fallback = not finite
        lookup = distances if finite else self.static_distance
        pool = finite or pool
        best = min(lookup.get(target, float("inf")) for _, target in pool)
        choices = [a for a, target in pool if lookup.get(target, float("inf")) == best]
        static_next = self.static_distance.get(pos, 10**6) - 1
        blocked_shortest = any(target in occupied and self.static_distance.get(target) == static_next
                               for _, target in options)
        return {
            "choices": choices,
            "tier": "safe" if minimum == 0 else "minimum_risk",
            "estimated_risk": minimum,
            "blocked_shortest": blocked_shortest,
            "no_open_neighbor": not bool(open_options),
            "no_snapshot_route": used_static_fallback,
            "distances": distances,
        }

    def route(self, state, action, decision):
        pos = tuple(int(x) for x in state[:2])
        dx, dy = DELTAS[action]
        nxt = (pos[0] + dx, pos[1] + dy)
        result = [pos, nxt]
        distances = decision["distances"]
        if nxt not in distances:
            return result
        while nxt != self.goal:
            candidates = [p for _, p in self.neighbors[nxt] if distances.get(p) == distances[nxt] - 1]
            if not candidates:
                break
            nxt = candidates[0]
            result.append(nxt)
        return result


class ReplanningQAgent(DynamicQAgent):
    """Local Q-values rank planner-admissible actions; rewards are unchanged."""

    def __init__(self, alpha=0.2, gamma=0.99, seed=42, prior=None, encoding="local"):
        if encoding != "local":
            raise ValueError("Delivery second uses local Q-state encoding")
        super().__init__(alpha, gamma, seed, prior, encoding)

    def select_constrained(self, state, choices, epsilon=0):
        if not choices or not 0 <= epsilon <= 1:
            raise ValueError("Need admissible actions and epsilon in [0,1]")
        if self.base.rng.random() < epsilon:
            return int(self.base.rng.choice(choices))
        values = self.values(state)
        best = max(values[a] for a in choices)
        return int(self.base.rng.choice([a for a in choices if values[a] == best]))

    def update_constrained(self, state, action, reward, nxt, terminated, next_choices):
        key = self.state_key(state)
        if key not in self.q:
            self.q[key] = self.values(state).copy()
        target = float(reward)
        if not terminated:
            if not next_choices:
                raise ValueError("Nonterminal target needs admissible next actions")
            target += self.base.gamma * max(self.values(nxt)[a] for a in next_choices)
        self.q[key][action] += self.base.alpha * (target - self.q[key][action])

    def save(self, path, env):
        keys = np.asarray(list(self.q), dtype=np.int16).reshape(-1, 3)
        values = np.asarray(list(self.q.values()), dtype=float).reshape(-1, 4)
        np.savez_compressed(path, keys=keys, values=values, prior=self.prior,
                            n_robots=env.n_robots, layout=np.asarray(env.layout),
                            alpha=self.base.alpha, gamma=self.base.gamma,
                            version=2, encoding="local", rewards=[100, -10, -20, -5, -1],
                            controller="snapshot_bfs_one_step_safety_v1")

    @classmethod
    def load(cls, path, env, seed=42):
        with np.load(path, allow_pickle=False) as data:
            if str(data.get("controller", "")) != "snapshot_bfs_one_step_safety_v1":
                raise ValueError("Not a delivery-second hybrid model")
        return super().load(path, env, seed)
