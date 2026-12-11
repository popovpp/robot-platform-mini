"""Прогон профиля core до терминального статуса задачи."""

from __future__ import annotations

import json
from pathlib import Path

from robot_platform.application.logging import log_json
from robot_platform.composition import ManualStack
from robot_platform.domain.task import TaskStatus


async def run_core_profile(
    stack: ManualStack,
    plan_path: Path,
    *,
    fail_lidar_after: str | None = None,
) -> int:
    """Принимает заранее заданный план и не выходит, пока задача не станет терминальной."""
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    log_json(
        "bootstrap",
        "run started",
        profile="core",
        world_id=stack.world.world_id,
        seed=stack.simulator.config.seed,
        dt_s=stack.simulator.config.dt_s,
    )
    await stack.adapter.connect()

    def on_visit(waypoint_id: str) -> None:
        """Включает отказ LiDAR после названной точки, если прогон этого просит."""
        if fail_lidar_after is not None and waypoint_id == fail_lidar_after:
            stack.adapter.set_sensor_fault("lidar", "sensor_failure", True)

    task = await stack.application.submit_command(payload, on_visit=on_visit)
    if task is None or task.status is not TaskStatus.COMPLETED:
        return 1
    return 0
