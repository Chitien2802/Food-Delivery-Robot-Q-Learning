"""Simultaneous movement with fully observed random obstacle robots."""

import numpy as np
import pygame
from gymnasium import spaces
from gymnasium.error import ResetNeeded

from .environment import DELTAS, RestaurantDeliveryEnv


class DynamicRestaurantEnv(RestaurantDeliveryEnv):
    """Observation: [agent_x, agent_y, D1_x, D1_y, ..., Dn_x, Dn_y].

    Robots choose uniformly from valid static neighbors plus STAY, independently
    of the delivery agent. All proposals use the same pre-step state. Conflicts
    among obstacle robots cancel their moves, including cascaded blocking.
    An agent/obstacle same-cell or edge-swap collision terminates with -20.
    Collision takes priority over goal/static/boundary events. Food is loaded
    at reset and obstacle robots start moving on the first agent action.
    """

    def __init__(self, n_robots=1, **kwargs):
        if not isinstance(n_robots, int) or isinstance(n_robots, bool) or not 1 <= n_robots <= 5:
            raise ValueError("n_robots must be an integer from 1 to 5")
        self.n_robots = n_robots
        self.robot_positions = []
        self.dynamic_collisions = 0
        self.stage_title = f"RESTAURANT 16x16 | Dynamic robots: {n_robots}"
        self.legend = "K: kitchen  G: delivery  T: table  P: plant  Blue D: robot"
        super().__init__(**kwargs)
        self.observation_space = spaces.MultiDiscrete([16] * (2 + 2 * n_robots))
        self.reward_range = (-20, 100)

    def _gen_grid(self, width, height):
        super()._gen_grid(width, height)
        free = [(x, y) for y, row in enumerate(self.layout) for x, c in enumerate(row)
                if c == "."]
        if len(free) < self.n_robots:
            raise ValueError("Not enough empty cells for obstacle robots")
        indices = self.np_random.choice(len(free), size=self.n_robots, replace=False)
        self.robot_positions = [free[int(i)] for i in indices]

    def reset(self, *, seed=None, options=None):
        self.dynamic_collisions = 0
        return super().reset(seed=seed, options=options)

    def gen_obs(self):
        return np.asarray((*self.agent_pos, *(v for pos in self.robot_positions for v in pos)), dtype=np.int64)

    def _info(self, success):
        info = super()._info(success)
        info["dynamic_collisions"] = self.dynamic_collisions
        return info

    def _is_free(self, pos):
        x, y = pos
        return 0 <= x < 16 and 0 <= y < 16 and self.layout[y][x] not in "#TP"

    @staticmethod
    def resolve_robot_conflicts(old, proposed):
        proposed = list(proposed)
        while True:
            blocked = set()
            for i in range(len(old)):
                for j in range(i):
                    if proposed[i] == proposed[j] or (proposed[i] == old[j] and proposed[j] == old[i]):
                        blocked.update((i, j))
            changed = False
            for i in blocked:
                if proposed[i] != old[i]:
                    proposed[i] = old[i]
                    changed = True
            if not changed:
                return proposed

    def _propose_robot_moves(self):
        proposed = []
        for x, y in self.robot_positions:
            candidates = [(x, y)] + [(x + dx, y + dy) for dx, dy in DELTAS if self._is_free((x + dx, y + dy))]
            proposed.append(candidates[int(self.np_random.integers(len(candidates)))])
        return self.resolve_robot_conflicts(self.robot_positions, proposed)

    def step(self, action):
        if not self._ready or self._finished:
            raise ResetNeeded("Call reset() before stepping a new episode")
        if not self.action_space.contains(action):
            raise ValueError("Action must be 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT")
        action = int(action)
        self.step_count += 1
        old_agent = tuple(self.agent_pos)
        dx, dy = DELTAS[action]
        target = (old_agent[0] + dx, old_agent[1] + dy)
        x, y = target
        if not (0 <= x < 16 and 0 <= y < 16):
            target = old_agent
            reward, event = -5, "out_of_bounds"
        elif not self._is_free(target):
            target = old_agent
            reward, event = -10, "static_collision"
        else:
            reward, event = -1, "move"
        old_robots = list(self.robot_positions)
        new_robots = self._propose_robot_moves()
        collision = any(
            target == new or (target == old and old_agent == new)
            for old, new in zip(old_robots, new_robots)
        )
        self.agent_pos = target
        self.agent_dir = (3, 1, 2, 0)[action]
        self.robot_positions = new_robots
        success = target == self.goal_pos and not collision
        if collision:
            reward, event = -20, "dynamic_collision"
            self.dynamic_collisions += 1
        elif success:
            reward, event = 100, "delivered"
        # Counters count attempted static/boundary collisions even if a dynamic
        # collision supersedes their reward on the same transition.
        self.static_collisions += int(not self._is_free((old_agent[0] + dx, old_agent[1] + dy)) and 0 <= x < 16 and 0 <= y < 16)
        self.out_of_bounds += int(not (0 <= x < 16 and 0 <= y < 16))
        terminated = collision or success
        truncated = not terminated and self.step_count >= self.max_steps
        self.last_reward, self.last_event = reward, event
        self.episode_return += reward
        self._finished = terminated or truncated
        info = self._info(success)
        info["end_reason"] = "dynamic_collision" if collision else "success" if success else "timeout" if truncated else None
        # Food is still on board when a collision ends the episode.
        info["has_food"] = not success
        if self.render_mode == "human":
            self.render()
        return self.gen_obs(), reward, terminated, truncated, info

    def render(self):
        mode = self.render_mode
        self.render_mode = "rgb_array"
        try:
            frame = super().render()
        finally:
            self.render_mode = mode
        surface = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
        font = pygame.font.Font(None, 20)
        for x, y in getattr(self, "planned_route", [])[1:]:
            if (x, y) != tuple(self.agent_pos) and (x, y) not in self.robot_positions:
                pygame.draw.circle(surface, (235, 151, 25), (x * 36 + 18, y * 36 + 18), 3)
        for i, (x, y) in enumerate(self.robot_positions):
            center = (x * 36 + 18, y * 36 + 18)
            pygame.draw.circle(surface, (35, 85, 210), center, 13)
            text = font.render(f"D{i + 1}", True, (255, 255, 255))
            surface.blit(text, text.get_rect(center=center))
            if (x, y) == tuple(self.agent_pos):
                pygame.draw.circle(surface, (199, 43, 52), center, 16, width=3)
        if mode == "human":
            if self.window is None:
                pygame.display.init()
                self.window = pygame.display.set_mode(surface.get_size())
            pygame.display.set_caption("Restaurant Delivery - Dynamic obstacles")
            self.window.blit(surface, (0, 0))
            pygame.display.flip()
        return pygame.surfarray.array3d(surface).transpose(1, 0, 2).copy()
