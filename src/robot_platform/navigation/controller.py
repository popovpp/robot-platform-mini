"""Контроллер следования по уже построенным точкам."""

from __future__ import annotations

import math

from robot_platform.domain.geometry import (
    Point2D,
    Pose,
    VelocityCommand,
    normalize_angle,
)


class PathController:
    """Ведёт центр корпуса по точкам. Индекс сдвигает навигация, не сам контроллер."""

    def __init__(
        self,
        points: list[Point2D],
        *,
        tolerance_m: float,
        angular_kp: float,
        slowdown_m: float,
        max_linear_m_s: float,
        max_angular_rad_s: float,
    ) -> None:
        """Запоминает путь и пределы скорости."""
        self.points = points
        self.tolerance_m = tolerance_m
        self.angular_kp = angular_kp
        self.slowdown_m = slowdown_m
        self.max_linear_m_s = max_linear_m_s
        self.max_angular_rad_s = max_angular_rad_s
        self.index = 0
        self.arrived = False
        self.holding = False

    def command(self, pose: Pose) -> VelocityCommand:
        """Считает скорость к текущей точке. В допуске отдаёт ноль и индекс не двигает."""
        if not self.points:
            self.arrived = True
            self.holding = True
            return VelocityCommand(linear=0.0, angular=0.0)
        target = self.points[self.index]
        delta_x = target.x - pose.x
        delta_y = target.y - pose.y
        distance = math.hypot(delta_x, delta_y)
        final = self.index == len(self.points) - 1
        if distance <= self.tolerance_m:
            self.holding = True
            if final:
                self.arrived = True
            return VelocityCommand(linear=0.0, angular=0.0)
        self.holding = False
        heading = math.atan2(delta_y, delta_x)
        error = normalize_angle(heading - pose.theta)
        angular = max(
            -self.max_angular_rad_s,
            min(self.max_angular_rad_s, self.angular_kp * error),
        )
        aligned = max(0.0, math.cos(error))
        slowdown = min(1.0, distance / self.slowdown_m)
        linear = self.max_linear_m_s * aligned * slowdown
        return VelocityCommand(linear=linear, angular=angular)

    def release_next(self) -> bool:
        """Включает следующую точку маршрута. На последней точке возвращает ложь."""
        if self.index >= len(self.points) - 1:
            return False
        self.index += 1
        self.holding = False
        self.arrived = False
        return True
