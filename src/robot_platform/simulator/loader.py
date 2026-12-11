"""Загрузка мира из JSON."""

from __future__ import annotations

import json
from pathlib import Path

from robot_platform.domain.world import World


def load_world(path: Path, *, robot_radius_m: float) -> World:
    """Читает мир и проверяет, что старт в базе физически допустим."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    world = World.model_validate(payload)
    world.ensure_start_is_free(robot_radius_m)
    return world
