"""Двумерная геометрия: метры, радианы, угол в диапазоне [-π, π)."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from robot_platform.domain.errors import DomainError

StableKey = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]


def require_finite(value: float, name: str) -> float:
    """Отклоняет NaN и бесконечность."""
    if not math.isfinite(value):
        raise DomainError(f"{name} должно быть конечным числом")
    return value


def normalize_angle(theta: float) -> float:
    """Приводит угол к диапазону [-π, π)."""
    require_finite(theta, "theta")
    wrapped = math.fmod(theta + math.pi, 2 * math.pi)
    if wrapped < 0:
        wrapped += 2 * math.pi
    wrapped -= math.pi
    if wrapped == math.pi or wrapped == -0.0:
        return -math.pi if wrapped == math.pi else 0.0
    return wrapped


class Point2D(BaseModel):
    """Точка на плоскости карты."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float
    y: float

    @field_validator("x", "y")
    @classmethod
    def finite(cls, value: float, info: object) -> float:
        """Проверяет, что координата конечна."""
        name = getattr(info, "field_name", None) or "coordinate"
        return require_finite(value, name)


class Pose(BaseModel):
    """Положение и курс робота."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float
    y: float
    theta: float

    @field_validator("x", "y")
    @classmethod
    def finite_xy(cls, value: float, info: object) -> float:
        """Проверяет конечность x и y."""
        name = getattr(info, "field_name", None) or "coordinate"
        return require_finite(value, name)

    @field_validator("theta")
    @classmethod
    def wrapped_theta(cls, value: float) -> float:
        """Нормализует курс при создании позы."""
        return normalize_angle(value)


class Rectangle(BaseModel):
    """Ось-выровненный прямоугольник с положительными шириной и высотой."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @field_validator("x_min", "y_min", "x_max", "y_max")
    @classmethod
    def finite_bounds(cls, value: float, info: object) -> float:
        """Проверяет конечность границы."""
        name = getattr(info, "field_name", None) or "bound"
        return require_finite(value, name)

    def model_post_init(self, context: object) -> None:
        """Запрещает нулевую и отрицательную сторону."""
        del context
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise DomainError(
                "прямоугольник должен иметь положительные ширину и высоту"
            )

    def expanded(self, margin: float) -> Rectangle:
        """Возвращает прямоугольник, раздутый наружу на margin метров."""
        require_finite(margin, "margin")
        return Rectangle(
            x_min=self.x_min - margin,
            y_min=self.y_min - margin,
            x_max=self.x_max + margin,
            y_max=self.y_max + margin,
        )

    def intersects(self, other: Rectangle) -> bool:
        """Проверяет пересечение двух прямоугольников, включая касание."""
        return not (
            self.x_max < other.x_min
            or other.x_max < self.x_min
            or self.y_max < other.y_min
            or other.y_max < self.y_min
        )

    def distance_to_point(self, x: float, y: float) -> float:
        """Возвращает расстояние от точки до ближайшей точки прямоугольника."""
        closest_x = min(max(x, self.x_min), self.x_max)
        closest_y = min(max(y, self.y_min), self.y_max)
        return math.hypot(x - closest_x, y - closest_y)


class VelocityCommand(BaseModel):
    """Команда линейной и угловой скорости."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    linear: float
    angular: float

    @field_validator("linear", "angular")
    @classmethod
    def finite_speed(cls, value: float, info: object) -> float:
        """Проверяет конечность скорости."""
        name = getattr(info, "field_name", None) or "velocity"
        return require_finite(value, name)


def circle_hits_rectangle(x: float, y: float, radius: float, rect: Rectangle) -> bool:
    """Проверяет пересечение окружности корпуса с прямоугольником."""
    return rect.distance_to_point(x, y) <= radius


def segment_hits_rectangle(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    rect: Rectangle,
) -> bool:
    """Проверяет, задевает ли корпус отрезок перемещения."""
    samples = 8
    for index in range(samples + 1):
        weight = index / samples
        x = x0 + (x1 - x0) * weight
        y = y0 + (y1 - y0) * weight
        if circle_hits_rectangle(x, y, radius, rect):
            return True
    return False
