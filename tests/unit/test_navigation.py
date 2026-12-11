"""Проверки сетки и поиска пути без проезда робота."""

from __future__ import annotations

from pathlib import Path

from robot_platform.domain.geometry import Point2D, Pose
from robot_platform.navigation.controller import PathController
from robot_platform.navigation.grid import OccupancyGrid
from robot_platform.simulator.config import (
    load_navigation_config,
    load_simulator_config,
)
from robot_platform.simulator.loader import load_world

ROOT = Path(__file__).resolve().parents[2]


def _grid() -> OccupancyGrid:
    """Собирает сетку строительной площадки с нормативным запасом корпуса."""
    simulator_config = load_simulator_config(ROOT / "configs" / "simulator.yaml")
    navigation_config = load_navigation_config(ROOT / "configs" / "navigation.yaml")
    world = load_world(
        ROOT / "configs" / "worlds" / "construction_site.json",
        robot_radius_m=simulator_config.robot_radius_m,
    )
    inflation = simulator_config.robot_radius_m + navigation_config.safety_margin_m
    return OccupancyGrid(world, navigation_config.resolution_m, inflation)


def test_path_from_base_to_eastern_entrance_avoids_blocked_cells() -> None:
    """От базы до восточного входа есть путь только по свободным клеткам."""
    grid = _grid()
    start = grid.cell_of(2, 2)
    goal = grid.cell_of(20, 10)
    path = grid.plan(start, goal)
    assert path is not None
    assert path[0] == start
    assert path[-1] == goal
    assert all(not grid.blocked[cell] for cell in path)


def test_cell_inside_block_has_no_path() -> None:
    """Клетка внутри central_block не является целью."""
    grid = _grid()
    start = grid.cell_of(2, 2)
    blocked = grid.cell_of(12, 10)
    assert grid.blocked[blocked]
    assert grid.plan(start, blocked) is None


def test_north_yard_is_unreachable() -> None:
    """Клетка запретной зоны недостижима: ответ None, а не пустой список."""
    grid = _grid()
    goal = grid.cell_of(2.0, 18.0)
    assert grid.blocked[goal]
    assert grid.plan(grid.cell_of(2.0, 2.0), goal) is None


def test_inflated_obstacle_blocks_cell_outside_raw_rectangle() -> None:
    """Клетка вне central_block, но внутри запаса корпуса, непроходима."""
    grid = _grid()
    assert grid.blocked[grid.cell_of(9.6, 10.0)]
    assert not grid.blocked[grid.cell_of(9.0, 10.0)]


def test_diagonal_does_not_cut_blocked_corner() -> None:
    """Диагональ запрещена, если хотя бы один ортогональный сосед непроходим."""
    grid = _grid()
    start = (16, 8)
    goal = (17, 9)
    assert not grid.blocked[start]
    assert not grid.blocked[goal]
    assert not grid.blocked[(16, 9)]
    grid.blocked[(17, 8)] = True
    path = grid.plan(start, goal)
    assert path == [start, (16, 9), goal]


def test_controller_stops_at_a_route_point_without_advancing() -> None:
    """В допуске 0,10 м скорость нулевая, индекс сдвигает только release_next."""
    controller = PathController(
        [Point2D(x=0.0, y=0.0), Point2D(x=1.0, y=0.0)],
        tolerance_m=0.10,
        angular_kp=2.0,
        slowdown_m=0.5,
        max_linear_m_s=0.8,
        max_angular_rad_s=1.5,
    )
    command = controller.command(Pose(x=0.0, y=0.0, theta=0.0))
    assert command.linear == 0.0
    assert command.angular == 0.0
    assert controller.index == 0
    assert controller.holding
    assert not controller.arrived
    assert controller.release_next()
    assert controller.index == 1
