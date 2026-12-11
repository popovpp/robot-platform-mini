"""Сквозной прогон фиксированного плана инспекции в ручном времени."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

from robot_platform.application.fixed_plan import run_fixed_plan
from robot_platform.composition import build_manual_stack
from robot_platform.domain.task import TaskStatus

ROOT = Path(__file__).resolve().parents[2]

_PLAN = {
    "intent": "ACTION",
    "actions": [
        {"skill": "inspect_area", "parameters": {"area_id": "eastern_wing"}},
        {"skill": "return_to_base", "parameters": {}},
    ],
    "clarification_question": None,
}


def test_fixed_plan_visits_eastern_wing_and_returns() -> None:
    """Одна задача проходит точки крыла в порядке мира и останавливается на базе."""
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        await stack.adapter.connect()
        task = await run_fixed_plan(
            _PLAN,
            world=stack.world,
            navigation=stack.navigation,
            robot=stack.adapter,
            bind_task=stack.adapter.set_task,
        )
        assert task is not None
        assert task.status is TaskStatus.COMPLETED
        assert [visit.waypoint_id for visit in task.result.visits] == [
            "eastern_entrance",
            "eastern_waypoint_1",
            "eastern_waypoint_2",
            "eastern_waypoint_3",
            "base",
        ]
        state = await stack.adapter.get_state()
        base = stack.world.waypoint(stack.world.base_waypoint_id)
        assert state.velocity.linear == 0.0
        assert state.velocity.angular == 0.0
        assert math.hypot(state.pose.x - base.x, state.pose.y - base.y) <= 0.10

    asyncio.run(run())


def test_invalid_plan_does_not_create_a_task() -> None:
    """Битый JSON не создаёт задачу и не двигает робота."""
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        await stack.adapter.connect()
        task = await run_fixed_plan(
            {
                "intent": "ACTION",
                "actions": [],
                "clarification_question": None,
                "extra": True,
            },
            world=stack.world,
            navigation=stack.navigation,
            robot=stack.adapter,
        )
        assert task is None
        state = await stack.adapter.get_state()
        base = stack.world.waypoint(stack.world.base_waypoint_id)
        assert state.pose.x == base.x
        assert state.pose.y == base.y

    asyncio.run(run())
