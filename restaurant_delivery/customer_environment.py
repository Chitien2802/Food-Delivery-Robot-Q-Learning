"""One kitchen, four customer stops; exactly one destination per episode."""

import numpy as np
import pygame
from gymnasium import spaces

from .dynamic_environment import DynamicRestaurantEnv
from .environment import default_layout


CUSTOMERS = ((5, 3), (9, 3), (5, 8), (13, 8))


def customer_schedule(episodes, seed):
    """Random blocks of all 4 customers, with no adjacent repeated customer.

    For 20 episodes each table appears 5 times. Randomness is reproducible
    and independent of the obstacle/environment random generators.
    """
    if episodes < 1:
        raise ValueError("episodes must be positive")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4091]))
    order = []
    while len(order) < episodes:
        block = rng.permutation(4).tolist()
        if order and block[0] == order[-1]:
            index = int(rng.integers(1, 4))
            block[0], block[index] = block[index], block[0]
        order.extend(block)
    return order[:episodes]


class CustomerDeliveryEnv(DynamicRestaurantEnv):
    """Full observation: agent xy, obstacle xy pairs, customer ID (0..3).

    Visiting an inactive delivery stop is an ordinary -1 step. Food is loaded
    automatically at the kitchen on reset, exactly one order per episode.
    """

    customer_positions = CUSTOMERS

    def __init__(self, **kwargs):
        self.customer_id = 0
        self._pending_customer = None
        self.base_layout = tuple(row.replace("G", ".") for row in default_layout())
        for x, y in CUSTOMERS:
            if self.base_layout[y][x] != ".":
                raise ValueError("Customer stops must be walkable floor cells")
        super().__init__(layout=self.layout_for(0), **kwargs)
        self.observation_space = spaces.MultiDiscrete([16] * (2 + 2 * self.n_robots) + [4])

    def layout_for(self, customer_id):
        rows = [list(row) for row in self.base_layout]
        x, y = self.customer_positions[customer_id]
        rows[y][x] = "G"
        return tuple("".join(row) for row in rows)

    def reset(self, *, seed=None, options=None):
        selected = (options or {}).get("customer_id")
        if selected is not None and (not isinstance(selected, (int, np.integer)) or isinstance(selected, bool) or not 0 <= selected < 4):
            raise ValueError("customer_id must be 0,1,2,3")
        self._pending_customer = selected
        self.planned_route = []
        return super().reset(seed=seed, options=options)

    def _gen_grid(self, width, height):
        self.customer_id = int(self.np_random.integers(4)) if self._pending_customer is None else int(self._pending_customer)
        self.goal_pos = self.customer_positions[self.customer_id]
        self.layout = self.layout_for(self.customer_id)
        self.stage_title = f"FOUR CUSTOMERS | Kitchen -> Table {self.customer_id + 1} {self.goal_pos}"
        self.legend = f"C1-C4: customer stops | Gold: target C{self.customer_id + 1}"
        super()._gen_grid(width, height)

    def gen_obs(self):
        return np.append(super().gen_obs(), self.customer_id).astype(np.int64)

    def _info(self, success):
        return {**super()._info(success), "customer_id": self.customer_id + 1,
                "goal_x": self.goal_pos[0], "goal_y": self.goal_pos[1]}

    def demo_customer_schedule(self, episodes, seed):
        return customer_schedule(episodes, seed)

    def render(self):
        mode = self.render_mode
        self.render_mode = "rgb_array"
        try:
            frame = super().render()
        finally:
            self.render_mode = mode
        surface = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
        font, tiny = pygame.font.Font(None, 22), pygame.font.Font(None, 15)
        occupied = set(self.robot_positions) | {tuple(self.agent_pos)}
        for index, (x, y) in enumerate(self.customer_positions):
            rect = pygame.Rect(x * 36 + 2, y * 36 + 2, 32, 32)
            active = index == self.customer_id
            border = (229, 147, 10) if active else (115, 125, 145)
            if (x, y) not in occupied:
                pygame.draw.rect(surface, (255, 224, 118) if active else (222, 228, 239), rect)
                label = font.render(f"C{index + 1}", True, (25, 30, 40))
                surface.blit(label, label.get_rect(center=rect.center))
            else:
                surface.blit(tiny.render(f"C{index + 1}", True, (10, 10, 10)), rect.topleft)
            pygame.draw.rect(surface, border, rect, 3 if active else 1)
        if mode == "human":
            if self.window is None:
                pygame.display.init()
                self.window = pygame.display.set_mode(surface.get_size())
            self.window.blit(surface, (0, 0))
            pygame.display.flip()
        return pygame.surfarray.array3d(surface).transpose(1, 0, 2).copy()
