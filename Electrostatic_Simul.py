import math
import numpy as np
import pygame

K = 8.99e9
WIDTH, HEIGHT = 800, 600
HALF_W, HALF_H = WIDTH / 2, HEIGHT / 2
CHARGE_RADIUS = 15
LINES_PER_CHARGE = 16
STEP = 3.0
MAX_STEPS = 3000


def to_screen(p):
    return np.array([HALF_W + p[0], HALF_H - p[1]])


def ask_point(label, default):
    raw_x = input(f"Enter x-coordinate for {label} [{default[0]}]: ").strip()
    raw_y = input(f"Enter y-coordinate for {label} [{default[1]}]: ").strip()
    x = float(raw_x) if raw_x else default[0]
    y = float(raw_y) if raw_y else default[1]
    return np.array([x, y], dtype=float)


def electric_field(field_position, charges):
    e = np.zeros(2)
    for pos, q in charges:
        r = field_position - pos
        dist = np.hypot(r[0], r[1])
        if dist < 1e-9:
            continue
        e += K * q * r / dist**3
    return e


def direction_at(p, charges):
    e = electric_field(p, charges)
    mag = np.hypot(e[0], e[1])
    if mag == 0:
        return None
    return e / mag


def near_any_charge(p, charges):
    for pos, _ in charges:
        if np.hypot(p[0] - pos[0], p[1] - pos[1]) <= CHARGE_RADIUS:
            return True
    return False


def trace_line(start, sign, charges):
    points = [start.copy()]
    p = start.copy()

    for _ in range(MAX_STEPS):
        d1 = direction_at(p, charges)
        if d1 is None:
            break
        mid = p + sign * d1 * (STEP / 2)
        d2 = direction_at(mid, charges)
        if d2 is None:
            break
        p = p + sign * d2 * STEP
        points.append(p.copy())

        if near_any_charge(p, charges):
            break
        if not (-HALF_W - 50 <= p[0] <= HALF_W + 50 and -HALF_H - 50 <= p[1] <= HALF_H + 50):
            break

    return points


def build_field_lines(charges):
    has_positive = any(q > 0 for _, q in charges)
    lines = []
    for pos, q in charges:
        if q == 0:
            continue
        if has_positive and q < 0:
            continue
        sign = 1 if q > 0 else -1
        for i in range(LINES_PER_CHARGE):
            angle = 2 * math.pi * i / LINES_PER_CHARGE
            offset = np.array([math.cos(angle), math.sin(angle)]) * (CHARGE_RADIUS + 1)
            lines.append((trace_line(pos + offset, sign, charges), sign))
    return lines


def draw_arrowhead(surface, color, tip, direction, size=9):
    perp = np.array([-direction[1], direction[0]])
    base = tip - direction * size
    left = base + perp * (size * 0.5)
    right = base - perp * (size * 0.5)
    pygame.draw.polygon(surface, color, [tip, left, right])


def draw_field_line(surface, points, sign, color):
    if len(points) < 2:
        return
    screen_points = [to_screen(p) for p in points]
    pygame.draw.lines(surface, color, False, [(float(p[0]), float(p[1])) for p in screen_points], 2)

    mid = len(screen_points) // 2
    if 0 < mid < len(screen_points) - 1:
        seg = screen_points[mid + 1] - screen_points[mid - 1]
        length = np.hypot(seg[0], seg[1])
        if length > 0:
            draw_arrowhead(surface, color, screen_points[mid], sign * seg / length)


def draw_axes(surface):
    color = (60, 60, 60)
    pygame.draw.line(surface, color, (0, HALF_H), (WIDTH, HALF_H), 1)
    pygame.draw.line(surface, color, (HALF_W, 0), (HALF_W, HEIGHT), 1)


def main():
    print("Origin (0, 0) is the center of the window; +x is right, +y is up.")
    print(f"Keep x within +/-{int(HALF_W)} and y within +/-{int(HALF_H)}.")
    point_1 = ask_point("point 1 (positive charge)", (-150.0, 0.0))
    point_2 = ask_point("point 2 (negative charge)", (150.0, 0.0))

    if np.allclose(point_1, point_2):
        raise ValueError("The two charges cannot be at the same position")

    q1, q2 = 1.0, -1.0
    charges = [(point_1, q1), (point_2, q2)]

    print(f"First Point: {point_1}")
    print(f"Second Point: {point_2}")

    field_lines = build_field_lines(charges)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Electrostatic Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 28)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        screen.fill((20, 20, 20))
        draw_axes(screen)

        for points, sign in field_lines:
            draw_field_line(screen, points, sign, (230, 230, 120))

        for (pos, q), color, label in (
            (charges[0], (255, 80, 80), "+"),
            (charges[1], (80, 80, 255), "-"),
        ):
            sx, sy = to_screen(pos)
            center = (int(sx), int(sy))
            pygame.draw.circle(screen, color, center, CHARGE_RADIUS)
            text = font.render(label, True, (255, 255, 255))
            screen.blit(text, text.get_rect(center=center))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()