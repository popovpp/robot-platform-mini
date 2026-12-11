"""Шаблонный JSON-отчёт задачи. Модель его не пишет."""

from __future__ import annotations

from robot_platform.api.schemas import PoseBody, TaskReportBody, VisitBody
from robot_platform.domain.task import Task, TaskStatus

_PARTIAL = {TaskStatus.FAILED, TaskStatus.CANCELLED}


def build_report(task: Task) -> TaskReportBody:
    """Собирает отчёт из уже записанных посещений и кода ошибки."""
    return TaskReportBody(
        status=task.status.value,
        partial=task.status in _PARTIAL,
        error=task.error,
        visits=[
            VisitBody(
                waypoint_id=visit.waypoint_id,
                pose=PoseBody(x=visit.pose.x, y=visit.pose.y, theta=visit.pose.theta),
                lidar_status=visit.lidar_status.value,
            )
            for visit in task.result.visits
        ],
    )
