"""Проверки загрузки строительной площадки."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from robot_platform.domain.errors import DomainError
from robot_platform.domain.world import World

ROOT = Path(__file__).resolve().parents[2]
WORLD_PATH = ROOT / "configs" / "worlds" / "construction_site.json"


def test_construction_site_matches_the_spec() -> None:
    """Нормативный JSON принимается, порядок восточного крыла сохранён."""
    world = World.model_validate(json.loads(WORLD_PATH.read_text(encoding="utf-8")))
    world.ensure_start_is_free(0.25)
    assert world.width_m == 30
    assert world.height_m == 20
    assert world.area("eastern_wing").waypoint_ids == [
        "eastern_entrance",
        "eastern_waypoint_1",
        "eastern_waypoint_2",
        "eastern_waypoint_3",
    ]


def test_duplicate_waypoint_is_rejected() -> None:
    """Повтор ключа точки не проходит проверку."""
    payload = json.loads(WORLD_PATH.read_text(encoding="utf-8"))
    payload["waypoints"].append(dict(payload["waypoints"][0]))
    with pytest.raises(ValidationError):
        World.model_validate(payload)


def test_start_inside_obstacle_is_rejected() -> None:
    """База внутри central_block недопустима с учётом радиуса корпуса."""
    payload = json.loads(WORLD_PATH.read_text(encoding="utf-8"))
    payload["waypoints"][0]["x"] = 12
    payload["waypoints"][0]["y"] = 10
    world = World.model_validate(payload)
    with pytest.raises(DomainError):
        world.ensure_start_is_free(0.25)


def test_start_outside_map_is_rejected() -> None:
    """Корпус, вылезающий за границу карты, отклоняется."""
    payload = json.loads(WORLD_PATH.read_text(encoding="utf-8"))
    payload["waypoints"][0]["x"] = 0
    payload["waypoints"][0]["y"] = 0
    world = World.model_validate(payload)
    with pytest.raises(DomainError):
        world.ensure_start_is_free(0.25)
