"""Reward feedback and automatic episode scoreboard for the delivery demo."""

import pygame


def draw_demo_frame(env, episode, requested, completed, paused=False, notice=None, finished=False):
    """Return a surface; never advances the environment or changes rewards."""
    frame = env.render()
    base = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
    multiple = hasattr(env, "customer_positions")
    surface = pygame.Surface((base.get_width(), base.get_height() + (136 if multiple else 112)))
    surface.fill((24, 31, 44))
    surface.blit(base, (0, 0))
    font = pygame.font.Font(None, 23)
    successful = sum(row["is_success"] for row in completed)
    hits = sum(row["end_reason"] == "dynamic_collision" for row in completed)
    timeouts = sum(row["end_reason"] == "timeout" for row in completed)
    y = base.get_height() + 10
    status = "FINISHED" if finished else "PAUSED" if paused else "AUTO DEMO"
    lines = [
        f"{status} | Episode {episode}/{requested} | Completed {len(completed)}",
        f"Delivered {successful} | Dynamic collisions {hits} | Timeouts {timeouts}",
        f"Step reward {env.last_reward:+g} | Episode return {env.episode_return:+g}",
    ]
    if multiple:
        counts = [sum(row["is_success"] and row.get("customer_id") == c for row in completed) for c in range(1, 5)]
        lines.append("Delivered by table: " + " | ".join(f"C{c}: {counts[c - 1]}" for c in range(1, 5)))
    lines.append("Space: pause/resume | Esc: stop and save")
    for i, text in enumerate(lines):
        surface.blit(font.render(text, True, (242, 244, 249)), (10, y + i * 24))
    if notice:
        event, reward = notice["event"], notice["reward"]
        color = (23, 147, 82) if event == "delivered" else (192, 52, 48)
        label = {
            "delivered": "DELIVERED TO CUSTOMER",
            "dynamic_collision": "DYNAMIC COLLISION",
            "static_collision": "STATIC COLLISION",
            "out_of_bounds": "OUT OF BOUNDS",
            "timeout": "STEP LIMIT REACHED",
        }.get(event, event.upper())
        if event == "delivered" and multiple:
            label = f"DELIVERED TO TABLE C{env.customer_id + 1}"
        box = pygame.Rect(38, 235, surface.get_width() - 76, 112)
        pygame.draw.rect(surface, color, box, border_radius=12)
        title = pygame.font.Font(None, 30).render(label, True, (255, 255, 255))
        value = pygame.font.Font(None, 57).render(f"{reward:+g}", True, (255, 255, 255))
        surface.blit(title, title.get_rect(center=(box.centerx, box.top + 28)))
        surface.blit(value, value.get_rect(center=(box.centerx, box.top + 76)))
    return surface
