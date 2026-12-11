"""Проверки геометрии, позы и переходов задачи."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Pose, Rectangle, normalize_angle
from robot_platform.domain.navigation import NavigationGoal
from robot_platform.domain.task import StepRecord, Task, TaskStatus


def test_angle_wraps_into_half_open_interval() -> None:
    """Угол 3π сворачивается в -π, а π не остаётся верхней границей."""
    assert normalize_angle(3 * math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(0) == 0


def test_non_finite_pose_is_rejected() -> None:
    """Бесконечный курс не становится позой."""
    with pytest.raises(ValidationError):
        Pose(x=0, y=0, theta=math.inf)


def test_rectangle_must_have_positive_size() -> None:
    """Прямоугольник без площади отклоняется."""
    with pytest.raises(ValidationError):
        Rectangle(x_min=1, y_min=1, x_max=1, y_max=2)


def test_navigation_goal_has_one_target() -> None:
    """Нельзя задать сразу ключ точки и позу."""
    with pytest.raises(ValidationError):
        NavigationGoal(
            target_waypoint_id="base",
            target_pose=Pose(x=1, y=1, theta=0),
            position_tolerance_m=0.1,
            timeout_simulation_s=10,
        )


def test_failed_task_cannot_return_to_running() -> None:
    """Терминальный FAILED не возвращается в RUNNING."""
    now = datetime.now(UTC)
    task = Task(
        description="probe", created_at=now, steps=[StepRecord(skill="return_to_base")]
    )
    task.mark(TaskStatus.FAILED, now=now, error="boom")
    with pytest.raises(DomainError):
        task.mark(TaskStatus.RUNNING, now=now)
