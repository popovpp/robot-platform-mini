"""Имена и схемы skills. Исполнение смотрит только в этот реестр."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SkillSpec:
    """Имя skill, ключи параметров и речевые формы из промпта."""

    name: str
    required: frozenset[str]
    optional: frozenset[str] = frozenset()
    aliases: tuple[str, ...] = ()


def skill_registry() -> dict[str, SkillSpec]:
    """Возвращает skills среза и их схемы параметров."""
    specs = (
        SkillSpec("get_robot_state", frozenset(), aliases=("Get robot state",)),
        SkillSpec("get_battery_status", frozenset(), aliases=("Get battery status",)),
        SkillSpec(
            "navigate_to_waypoint",
            frozenset({"waypoint_id"}),
            aliases=("Navigate to waypoint", "Go to a named waypoint"),
        ),
        SkillSpec("inspect_area", frozenset({"area_id"}), aliases=("Inspect an area",)),
        SkillSpec("return_to_base", frozenset(), aliases=("Return to base",)),
        SkillSpec("stop_robot", frozenset(), aliases=("Stop robot",)),
        SkillSpec(
            "get_task_status",
            frozenset({"task_id"}),
            aliases=("Get task status",),
        ),
        SkillSpec(
            "cancel_current_task",
            frozenset(),
            aliases=("Cancel current task",),
        ),
        SkillSpec("warm_up", frozenset(), aliases=("Warm up",)),
        SkillSpec("repeat", frozenset(), aliases=("Repeat",)),
        SkillSpec("unlock", frozenset(), aliases=("Unlock",)),
    )
    return {spec.name: spec for spec in specs}
