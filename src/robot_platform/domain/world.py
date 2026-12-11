"""Карта, препятствия, запрещённые зоны и контрольные точки."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import (
    Point2D,
    Rectangle,
    StableKey,
    circle_hits_rectangle,
)


class Obstacle(BaseModel):
    """Статическое прямоугольное препятствие."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    obstacle_id: StableKey
    name: str
    bounds: Rectangle


class RestrictedZone(BaseModel):
    """Зона, запрещённая для планировщика. Физически она не обязана останавливать корпус."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    zone_id: StableKey
    name: str
    bounds: Rectangle


class Waypoint(BaseModel):
    """Именованная точка. Координаты приходят только из файла мира."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    waypoint_id: StableKey
    name: str
    x: float
    y: float

    def point(self) -> Point2D:
        """Возвращает координаты точки."""
        return Point2D(x=self.x, y=self.y)


class Area(BaseModel):
    """Зона инспекции и порядок обхода её точек."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    area_id: StableKey
    waypoint_ids: list[StableKey] = Field(min_length=1)


class World(BaseModel):
    """Загруженный мир. Геометрия больше нигде не копируется."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    world_id: StableKey
    name: str
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    base_waypoint_id: StableKey
    obstacles: list[Obstacle]
    restricted_zones: list[RestrictedZone]
    waypoints: list[Waypoint]
    areas: list[Area]

    @model_validator(mode="after")
    def references_exist(self) -> World:
        """Проверяет уникальность ключей и существование ссылок."""
        self._unique("препятствие", [item.obstacle_id for item in self.obstacles])
        self._unique("зона запрета", [item.zone_id for item in self.restricted_zones])
        self._unique("точка", [item.waypoint_id for item in self.waypoints])
        self._unique("область", [item.area_id for item in self.areas])
        known = {item.waypoint_id for item in self.waypoints}
        if self.base_waypoint_id not in known:
            raise DomainError(f"неизвестная база {self.base_waypoint_id}")
        for area in self.areas:
            for waypoint_id in area.waypoint_ids:
                if waypoint_id not in known:
                    raise DomainError(
                        f"область {area.area_id} ссылается на {waypoint_id}"
                    )
        for waypoint in self.waypoints:
            if not (
                0 <= waypoint.x <= self.width_m and 0 <= waypoint.y <= self.height_m
            ):
                raise DomainError(f"точка {waypoint.waypoint_id} вне карты")
        return self

    @staticmethod
    def _unique(label: str, keys: list[str]) -> None:
        """Отклоняет мир, если среди ключей одного вида есть повтор."""
        if len(keys) != len(set(keys)):
            raise DomainError(f"повторяющийся ключ: {label}")

    def waypoint(self, waypoint_id: str) -> Waypoint:
        """Возвращает точку по стабильному ключу."""
        for item in self.waypoints:
            if item.waypoint_id == waypoint_id:
                return item
        raise DomainError(f"неизвестная точка {waypoint_id}")

    def area(self, area_id: str) -> Area:
        """Возвращает зону инспекции по ключу."""
        for item in self.areas:
            if item.area_id == area_id:
                return item
        raise DomainError(f"неизвестная зона {area_id}")

    def ensure_start_is_free(self, robot_radius_m: float) -> None:
        """Проверяет, что корпус в базе не пересекает препятствие и границу карты."""
        if not math.isfinite(robot_radius_m) or robot_radius_m <= 0:
            raise DomainError("радиус робота должен быть положительным")
        base = self.waypoint(self.base_waypoint_id)
        if (
            base.x - robot_radius_m < 0
            or base.y - robot_radius_m < 0
            or base.x + robot_radius_m > self.width_m
            or base.y + robot_radius_m > self.height_m
        ):
            raise DomainError("стартовая поза выходит за границу карты")
        for obstacle in self.obstacles:
            if circle_hits_rectangle(base.x, base.y, robot_radius_m, obstacle.bounds):
                raise DomainError("стартовая поза внутри препятствия")
