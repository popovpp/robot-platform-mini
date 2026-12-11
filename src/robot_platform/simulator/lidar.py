"""Модель LiDAR. Показание читает её последнее измерение."""

from __future__ import annotations

import math

from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Pose, Rectangle
from robot_platform.domain.sensors import LiDARReading, TelemetryStatus
from robot_platform.domain.world import World


class Lidar:
    """Круговой скан. Наружу выходит только уже снятое измерение."""

    def __init__(
        self,
        *,
        beams: int,
        angle_increment_rad: float,
        range_min_m: float,
        range_max_m: float,
    ) -> None:
        """Запоминает число лучей, шаг угла и пределы дальности."""
        self._beams = beams
        self._angle_increment_rad = angle_increment_rad
        self._range_min_m = range_min_m
        self._range_max_m = range_max_m
        self._failed = False
        self._reading: LiDARReading | None = None

    @property
    def failed(self) -> bool:
        """Истина, пока датчик в отказе."""
        return self._failed

    def set_failed(self, failed: bool) -> None:
        """Включает или снимает отказ. Новый скан снимает measure."""
        self._failed = failed

    def measure(self, pose: Pose, world: World, simulation_time: float) -> None:
        """Снимает скан с текущей позы и запоминает его со временем измерения."""
        if self._failed:
            self._reading = LiDARReading(
                sensor_id="lidar",
                status=TelemetryStatus.FAILED,
                angle_min=pose.theta,
                angle_increment=self._angle_increment_rad,
                ranges=None,
                range_min=self._range_min_m,
                range_max=self._range_max_m,
                simulation_timestamp=simulation_time,
                error_code="sensor_failure",
            )
            return
        ranges = [
            _ray_range(
                pose.x,
                pose.y,
                pose.theta + index * self._angle_increment_rad,
                self._range_max_m,
                world,
            )
            for index in range(self._beams)
        ]
        self._reading = LiDARReading(
            sensor_id="lidar",
            status=TelemetryStatus.OK,
            angle_min=pose.theta,
            angle_increment=self._angle_increment_rad,
            ranges=ranges,
            range_min=self._range_min_m,
            range_max=self._range_max_m,
            simulation_timestamp=simulation_time,
        )

    def reading(self) -> LiDARReading:
        """Возвращает последнее измерение, не пересчитывая лучи."""
        if self._reading is None:
            raise DomainError("LiDAR ещё не снимал измерение")
        return self._reading


def _ray_range(
    x: float, y: float, angle: float, max_range: float, world: World
) -> float:
    """Возвращает дальность до препятствия или границу датчика, но не JSON Infinity."""
    direction_x = math.cos(angle)
    direction_y = math.sin(angle)
    best = max_range
    for obstacle in world.obstacles:
        distance = _ray_rectangle(
            x, y, direction_x, direction_y, obstacle.bounds, max_range
        )
        if distance is not None and distance < best:
            best = distance
    border = _ray_bounds(
        x, y, direction_x, direction_y, world.width_m, world.height_m, max_range
    )
    if border is not None and border < best:
        best = border
    return best


def _ray_bounds(
    x: float,
    y: float,
    direction_x: float,
    direction_y: float,
    width: float,
    height: float,
    max_range: float,
) -> float | None:
    """Расстояние до границы карты по лучу, если оно не дальше предела датчика."""
    hits: list[float] = []
    if direction_x > 0:
        hits.append((width - x) / direction_x)
    elif direction_x < 0:
        hits.append((0 - x) / direction_x)
    if direction_y > 0:
        hits.append((height - y) / direction_y)
    elif direction_y < 0:
        hits.append((0 - y) / direction_y)
    positive = [item for item in hits if 0 < item <= max_range]
    if not positive:
        return None
    return min(positive)


def _ray_rectangle(
    x: float,
    y: float,
    direction_x: float,
    direction_y: float,
    rect: Rectangle,
    max_range: float,
) -> float | None:
    """Расстояние до прямоугольника методом плит, если луч попадает в предел."""
    near_x, far_x = _slab(x, direction_x, rect.x_min, rect.x_max)
    near_y, far_y = _slab(y, direction_y, rect.y_min, rect.y_max)
    near = max(near_x, near_y)
    far = min(far_x, far_y)
    if near > far or far < 0:
        return None
    distance = near if near > 0 else far
    if distance <= 0 or distance > max_range:
        return None
    return distance


def _slab(
    origin: float, direction: float, low: float, high: float
) -> tuple[float, float]:
    """Интервал параметров луча, на котором он пересекает отрезок одной оси."""
    if abs(direction) < 1e-12:
        if low <= origin <= high:
            return (-math.inf, math.inf)
        return (math.inf, -math.inf)
    first = (low - origin) / direction
    second = (high - origin) / direction
    return (min(first, second), max(first, second))
