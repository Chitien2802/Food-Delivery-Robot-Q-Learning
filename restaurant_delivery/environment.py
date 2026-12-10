"""Four-direction navigation. Coordinates are (x, y), with y increasing down."""

from collections import deque
from enum import IntEnum
from pathlib import Path

import numpy as np
import pygame
from gymnasium import spaces
from gymnasium.error import ResetNeeded
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal, Wall
from minigrid.minigrid_env import MiniGridEnv


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0))
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "output" / "restaurant_delivery"

def default_layout():
    cells = [["." for _ in range(16)] for _ in range(16)]
    for i in range(16):
        cells[0][i] = cells[15][i] = "#"
        cells[i][0] = cells[i][15] = "#"
    for x0, y0 in ((3, 3), (7, 3), (11, 3), (3, 8), (7, 8), (11, 8)):
        for y in range(y0, y0 + 2):
            for x in range(x0, x0 + 2):
                cells[y][x] = "T"
    for x, y in ((2, 6), (6, 6), (10, 6), (13, 11), (5, 12)):
        cells[y][x] = "P"
    for y in range(11, 14):
        cells[y][8] = "#"
    cells[1][1] = "K"
    cells[14][14] = "G"
    return tuple("".join(row) for row in cells)


class RestaurantDeliveryEnv(MiniGridEnv):
    """Static, known map; observation is robot (x, y).

    Food is loaded automatically at reset. Event rewards are exclusive, so a
    delivery is +100 (not +99). Invalid moves consume one step and stay put.
    Heading is visual only and does not affect transitions. No dynamic robots
    or Q-learning are included in this first stage.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, max_steps=300, layout=None):
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, human or rgb_array")
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.layout = tuple(default_layout() if layout is None else layout)
        if len(self.layout) != 16 or any(len(row) != 16 for row in self.layout):
            raise ValueError("Layout must have exactly 16 rows and 16 columns")
        if set("".join(self.layout)) - set(".#TPKG"):
            raise ValueError("Unknown layout symbol")
        starts = [(x, y) for y, row in enumerate(self.layout) for x, c in enumerate(row) if c == "K"]
        goals = [(x, y) for y, row in enumerate(self.layout) for x, c in enumerate(row) if c == "G"]
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("Layout needs exactly one K and one G")
        self.start_pos, self.goal_pos = starts[0], goals[0]
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: "deliver food to the customer"),
            grid_size=16, max_steps=max_steps, render_mode=render_mode,
            highlight=False, tile_size=36,
        )
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.MultiDiscrete([16, 16])
        self.reward_range = (-10, 100)
        self._finished = True
        self._ready = False
        if self.shortest_path() is None:
            raise ValueError("Kitchen and customer must be connected")

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        for y, row in enumerate(self.layout):
            for x, symbol in enumerate(row):
                if symbol in "#TP":
                    self.put_obj(Wall(), x, y)
                elif symbol == "G":
                    self.put_obj(Goal(), x, y)
        self.agent_pos = self.start_pos
        self.agent_dir = 0

    def gen_obs(self):
        return np.asarray(self.agent_pos, dtype=np.int64)

    def reset(self, *, seed=None, options=None):
        self._finished = False
        self._ready = True
        self.episode_return = 0.0
        self.static_collisions = 0
        self.out_of_bounds = 0
        self.last_reward = 0
        self.last_event = "food_loaded"
        obs, _ = super().reset(seed=seed, options=options)
        return obs, self._info(False)

    def _info(self, success):
        return {
            "event": self.last_event, "is_success": success,
            "steps": self.step_count, "episode_return": self.episode_return,
            "static_collisions": self.static_collisions,
            "out_of_bounds": self.out_of_bounds,
            "has_food": not success,
        }

    def step(self, action):
        if not self._ready or self._finished:
            raise ResetNeeded("Call reset() before stepping a new episode")
        if not self.action_space.contains(action):
            raise ValueError("Action must be 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT")
        action = int(action)
        self.step_count += 1
        dx, dy = DELTAS[action]
        x, y = self.agent_pos
        nx, ny = x + dx, y + dy
        self.agent_dir = (3, 1, 2, 0)[action]
        terminated = False
        if not (0 <= nx < self.width and 0 <= ny < self.height):
            reward, self.last_event = -5, "out_of_bounds"
            self.out_of_bounds += 1
        elif self.layout[ny][nx] in "#TP":
            reward, self.last_event = -10, "static_collision"
            self.static_collisions += 1
        else:
            self.agent_pos = (nx, ny)
            terminated = self.agent_pos == self.goal_pos
            reward = 100 if terminated else -1
            self.last_event = "delivered" if terminated else "move"
        # Delivery takes priority when it happens on the final allowed step.
        truncated = not terminated and self.step_count >= self.max_steps
        self.last_reward = reward
        self.episode_return += reward
        self._finished = terminated or truncated
        info = self._info(terminated)
        info["end_reason"] = "success" if terminated else "timeout" if truncated else None
        if self.render_mode == "human":
            self.render()
        return self.gen_obs(), reward, terminated, truncated, info

    def shortest_path(self, start=None):
        """BFS reference actions on the static map; this is not a learned policy."""
        start = self.start_pos if start is None else tuple(start)
        queue, parents = deque([start]), {start: None}
        while queue:
            pos = queue.popleft()
            if pos == self.goal_pos:
                path = []
                while parents[pos] is not None:
                    pos, action = parents[pos]
                    path.append(action)
                return list(reversed(path))
            for action, (dx, dy) in enumerate(DELTAS):
                nxt = (pos[0] + dx, pos[1] + dy)
                x, y = nxt
                if 0 <= x < 16 and 0 <= y < 16 and self.layout[y][x] not in "#TP" and nxt not in parents:
                    parents[nxt] = (pos, action)
                    queue.append(nxt)
        return None

    def render(self):
        if not self._ready:
            raise ResetNeeded("Call reset() before render()")
        pygame.font.init()
        tile, hud = 36, 126
        surface = pygame.Surface((16 * tile, 16 * tile + hud))
        surface.fill((243, 240, 230))
        font = pygame.font.Font(None, 22)
        for y, row in enumerate(self.layout):
            for x, symbol in enumerate(row):
                rect = pygame.Rect(x * tile, y * tile, tile, tile)
                color = {"#": (73, 82, 94), "T": (154, 104, 61), "P": (55, 134, 79), "K": (247, 190, 65), "G": (90, 190, 200)}.get(symbol, (243, 240, 230))
                pygame.draw.rect(surface, color, rect)
                pygame.draw.rect(surface, (203, 203, 193), rect, 1)
                if symbol in "TPKG":
                    text = font.render(symbol, True, (20, 25, 30))
                    surface.blit(text, text.get_rect(center=rect.center))
        x, y = self.agent_pos
        pygame.draw.circle(surface, (199, 43, 52), (x * tile + tile // 2, y * tile + tile // 2), 12)
        label = font.render("R", True, (255, 255, 255))
        surface.blit(label, label.get_rect(center=(x * tile + tile // 2, y * tile + tile // 2)))
        lines = [
            getattr(self, "stage_title", "RESTAURANT 16x16 | Stage 1: static map"),
            getattr(self, "legend", "K: kitchen  G: delivery  T: table  P: plant  Red R: robot"),
            f"Steps: {self.step_count}/{self.max_steps}  Return: {self.episode_return:g}  Event: {self.last_event}",
            getattr(self, "controls", "Arrows/WASD: move | R: reset | Esc: quit"),
        ]
        for i, line in enumerate(lines):
            surface.blit(font.render(line, True, (25, 30, 35)), (10, 16 * tile + 10 + i * 27))
        if self.render_mode == "human":
            if self.window is None:
                pygame.display.init()
                self.window = pygame.display.set_mode(surface.get_size())
                pygame.display.set_caption("Restaurant Delivery - Stage 1")
            self.window.blit(surface, (0, 0))
            pygame.display.flip()
        return pygame.surfarray.array3d(surface).transpose(1, 0, 2).copy()
