"""Сценарии Safety: отказ LiDAR, новая задача, отмена и повтор прогона."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from robot_platform.composition import build_manual_stack
from robot_platform.domain.geometry import VelocityCommand
from robot_platform.domain.robot import MotionState
from robot_platform.domain.task import StepStatus, TaskStatus
from robot_platform.safety.guard import SafetyError

ROOT = Path(__file__).resolve().parents[2]

_INSPECT = {
    "intent": "ACTION",
    "actions": [
        {"skill": "inspect_area", "parameters": {"area_id": "eastern_wing"}},
        {"skill": "return_to_base", "parameters": {}},
    ],
    "clarification_question": None,
}

_RETURN = {
    "intent": "ACTION",
    "actions": [{"skill": "return_to_base", "parameters": {}}],
    "clarification_question": None,
}


def test_lidar_failure_then_reset_and_new_task() -> None:
    """Отказ после первой точки валит задачу, reset её не чинит, новая доезжает до базы."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()

        def fail_after_entrance(waypoint_id: str) -> None:
            if waypoint_id == "eastern_entrance":
                stack.simulator.set_lidar_failed(True)

        failed = await stack.application.submit_command(
            _INSPECT, on_visit=fail_after_entrance
        )
        assert failed is not None
        assert failed.status is TaskStatus.FAILED
        assert failed.error == "LIDAR_FAILED"
        assert [visit.waypoint_id for visit in failed.result.visits] == [
            "eastern_entrance"
        ]
        assert failed.steps[0].status is StepStatus.FAILED
        assert failed.steps[1].status is StepStatus.SKIPPED
        state = await stack.adapter.get_state()
        assert state.velocity.linear == 0.0
        assert state.velocity.angular == 0.0
        assert stack.safety.latched
        with pytest.raises(SafetyError):
            stack.application.reset()
        stack.simulator.set_lidar_failed(False)
        fresh = stack.simulator.lidar()
        assert fresh.ranges is not None
        command_id = failed.task_id
        stack.adapter.grant(command_id)
        await stack.adapter.set_velocity(
            VelocityCommand(linear=0.8, angular=0.0), command_id
        )
        pose_before = (state.pose.x, state.pose.y)
        stack.adapter.step()
        held = await stack.adapter.get_state()
        assert stack.safety.latched
        assert held.velocity.linear == 0.0
        assert (held.pose.x, held.pose.y) == pose_before
        stack.application.reset()
        assert not stack.safety.latched
        assert (await stack.adapter.get_state()).motion_state is MotionState.IDLE
        assert len(stack.application.tasks) == 1
        second = await stack.application.submit_command(_RETURN)
        assert second is not None
        assert second.status is TaskStatus.COMPLETED
        assert second.result.visits[-1].waypoint_id == "base"
        assert failed.status is TaskStatus.FAILED
        assert second.task_id != failed.task_id
        assert stack.application.tasks == [failed, second]

    asyncio.run(run())


def test_cancel_stops_motion_without_latch() -> None:
    """Отмена на ходу гасит скорость, хвост пропускает и latch не ставит."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        seen = {"ticks": 0}

        def cancel_while_moving() -> None:
            seen["ticks"] += 1
            if seen["ticks"] == 8:
                stack.application.request_cancel()

        task = await stack.application.submit_command(
            _INSPECT, on_tick=cancel_while_moving
        )
        assert task is not None
        assert task.status is TaskStatus.CANCELLED
        assert task.steps[0].status is StepStatus.CANCELLED
        assert task.steps[1].status is StepStatus.SKIPPED
        state = await stack.adapter.get_state()
        assert state.velocity.linear == 0.0
        assert state.velocity.angular == 0.0
        assert state.simulation_timestamp == pytest.approx(0.35)
        assert not stack.safety.latched
        finished_at = task.finished_at
        again = await stack.application.cancel_current_task()
        assert again is task
        assert again is not None
        assert again.status is TaskStatus.CANCELLED
        assert again.finished_at == finished_at

    asyncio.run(run())


def test_running_task_rejects_a_second_action() -> None:
    """Пока первая задача едет, второй ACTION движение не получает."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        conflicts: list[str] = []

        def ask_again() -> None:
            code = stack.application.motion_conflict(_RETURN)
            if code is not None:
                conflicts.append(code)

        task = await stack.application.submit_command(_RETURN, on_tick=ask_again)
        assert task is not None
        assert task.status is TaskStatus.COMPLETED
        assert conflicts
        assert set(conflicts) == {"TASK_CONFLICT"}
        assert stack.application.tasks == [task]

    asyncio.run(run())


def test_same_plan_repeats_the_same_poses() -> None:
    """Один и тот же план дважды даёт те же позы посещений."""

    async def once() -> list[tuple[str, float, float, float]]:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        task = await stack.application.submit_command(_INSPECT)
        assert task is not None
        assert task.status is TaskStatus.COMPLETED
        return [
            (visit.waypoint_id, visit.pose.x, visit.pose.y, visit.pose.theta)
            for visit in task.result.visits
        ]

    first = asyncio.run(once())
    second = asyncio.run(once())
    assert [item[0] for item in first] == [
        "eastern_entrance",
        "eastern_waypoint_1",
        "eastern_waypoint_2",
        "eastern_waypoint_3",
        "base",
    ]
    assert len(first) == len(second)
    for left, right in zip(first, second, strict=True):
        assert left[0] == right[0]
        assert left[1] == pytest.approx(right[1])
        assert left[2] == pytest.approx(right[2])
        assert left[3] == pytest.approx(right[3])
