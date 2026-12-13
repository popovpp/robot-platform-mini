"""Имена и схемы skills. Исполнение смотрит только в этот реестр."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SkillSpec:
    """Имя skill и допустимые ключи параметров."""

    name: str
    required: frozenset[str]
    optional: frozenset[str] = frozenset()


def skill_registry() -> dict[str, SkillSpec]:
    """Возвращает skills среза и их схемы параметров."""
    specs = (
        SkillSpec("get_robot_state", frozenset()),
        SkillSpec("get_battery_status", frozenset()),
        SkillSpec("navigate_to_waypoint", frozenset({"waypoint_id"})),
        SkillSpec("inspect_area", frozenset({"area_id"})),
        SkillSpec("return_to_base", frozenset()),
        SkillSpec("stop_robot", frozenset()),
        SkillSpec("get_task_status", frozenset({"task_id"})),
        SkillSpec("cancel_current_task", frozenset()),
        SkillSpec("warm_up", frozenset()),
    )
    return {spec.name: spec for spec in specs}
