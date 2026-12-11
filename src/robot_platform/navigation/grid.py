"""Сетка занятости и поиск пути A*."""

from __future__ import annotations

import heapq
import math

from robot_platform.domain.geometry import Point2D, Rectangle
from robot_platform.domain.world import World

SQRT2 = math.sqrt(2)
_NEIGHBORS = (
    (1, 0, 1.0),
    (0, 1, 1.0),
    (-1, 0, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
    (1, -1, SQRT2),
)


class OccupancyGrid:
    """Клетки, пересекающие раздутые препятствия, зоны и границу, непроходимы."""

    def __init__(self, world: World, resolution_m: float, inflation_m: float) -> None:
        """Строит сетку 0.25 м для карты 30×20 м как 120×80 клеток."""
        self.resolution_m = resolution_m
        self.width = round(world.width_m / resolution_m)
        self.height = round(world.height_m / resolution_m)
        self.blocked = self._build(world, inflation_m)

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """Переводит координату мира в индекс клетки."""
        column = min(self.width - 1, max(0, math.floor(x / self.resolution_m)))
        row = min(self.height - 1, max(0, math.floor(y / self.resolution_m)))
        return column, row

    def center(self, column: int, row: int) -> Point2D:
        """Возвращает центр клетки."""
        return Point2D(
            x=(column + 0.5) * self.resolution_m,
            y=(row + 0.5) * self.resolution_m,
        )

    def plan(
        self, start: tuple[int, int], goal: tuple[int, int]
    ) -> list[tuple[int, int]] | None:
        """Ищет путь A*. Пустой список не используется вместо ошибки."""
        if (
            self._out(start)
            or self._out(goal)
            or self.blocked[start]
            or self.blocked[goal]
        ):
            return None
        if start == goal:
            return [start]
        counter = 0
        open_set: list[tuple[float, float, int, int, int]] = []
        heapq.heappush(open_set, (0.0, 0.0, counter, start[0], start[1]))
        came: dict[tuple[int, int], tuple[int, int]] = {}
        cost = {start: 0.0}
        while open_set:
            _, negative_g, _, column, row = heapq.heappop(open_set)
            current = (column, row)
            if -negative_g > cost[current] + 1e-9:
                continue
            if current == goal:
                return _reconstruct(came, current)
            for shift_x, shift_y, step_cost in _NEIGHBORS:
                nxt = (column + shift_x, row + shift_y)
                if self._out(nxt) or self.blocked[nxt]:
                    continue
                if shift_x != 0 and shift_y != 0:
                    side_a = (column + shift_x, row)
                    side_b = (column, row + shift_y)
                    if self.blocked[side_a] or self.blocked[side_b]:
                        continue
                new_cost = cost[current] + step_cost
                if new_cost >= cost.get(nxt, math.inf):
                    continue
                cost[nxt] = new_cost
                came[nxt] = current
                counter += 1
                estimate = new_cost + _octile(nxt[0] - goal[0], nxt[1] - goal[1])
                heapq.heappush(open_set, (estimate, -new_cost, counter, nxt[0], nxt[1]))
        return None

    def _out(self, cell: tuple[int, int]) -> bool:
        """Клетка лежит вне границ сетки."""
        return not (0 <= cell[0] < self.width and 0 <= cell[1] < self.height)

    def _build(self, world: World, inflation_m: float) -> dict[tuple[int, int], bool]:
        """Помечает клетки у границы, препятствий и запретных зон как занятые."""
        blocked: dict[tuple[int, int], bool] = {}
        expanded = [item.bounds.expanded(inflation_m) for item in world.obstacles]
        expanded.extend(
            item.bounds.expanded(inflation_m) for item in world.restricted_zones
        )
        inset = Rectangle(
            x_min=inflation_m,
            y_min=inflation_m,
            x_max=world.width_m - inflation_m,
            y_max=world.height_m - inflation_m,
        )
        for column in range(self.width):
            for row in range(self.height):
                cell = Rectangle(
                    x_min=column * self.resolution_m,
                    y_min=row * self.resolution_m,
                    x_max=(column + 1) * self.resolution_m,
                    y_max=(row + 1) * self.resolution_m,
                )
                outside = not inset.intersects(cell) or not _cell_inside(cell, inset)
                hits = any(cell.intersects(rect) for rect in expanded)
                blocked[(column, row)] = outside or hits
        return blocked


def _cell_inside(cell: Rectangle, inset: Rectangle) -> bool:
    """Клетка целиком лежит внутри отступа от границы карты."""
    return (
        cell.x_min >= inset.x_min
        and cell.y_min >= inset.y_min
        and cell.x_max <= inset.x_max
        and cell.y_max <= inset.y_max
    )


def _octile(delta_x: int, delta_y: int) -> float:
    """Октильная оценка: ортогональный шаг стоит 1, диагональный — √2."""
    dx = abs(delta_x)
    dy = abs(delta_y)
    return max(dx, dy) + (SQRT2 - 1) * min(dx, dy)


def _reconstruct(
    came: dict[tuple[int, int], tuple[int, int]],
    current: tuple[int, int],
) -> list[tuple[int, int]]:
    """Собирает путь от цели к старту и разворачивает его."""
    path = [current]
    while current in came:
        current = came[current]
        path.append(current)
    path.reverse()
    return path
