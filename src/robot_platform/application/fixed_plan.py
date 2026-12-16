"""Фиксированный план профиля core: валидация и последовательное исполнение."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from robot_platform.application.logging import log_json
from robot_platform.domain.errors import DomainError
from robot_platform.domain.navigation import NavigationStatus
from robot_platform.domain.robot import StopResult
from robot_platform.domain.sensors import LiDARReading
from robot_platform.domain.task import (
    StepRecord,
    StepStatus,
    Task,
    TaskResult,
    TaskSource,
    TaskStatus,
    VisitRecord,
)
from robot_platform.domain.world import World
from robot_platform.navigation.hooks import RunObserver
from robot_platform.navigation.service import NavigationService
from robot_platform.robot.interfaces import RobotPort
from robot_platform.skills.registry import skill_registry


class Intent(StrEnum):
    """Тип намерения в структурированном плане."""

    ACTION = "ACTION"
    STOP = "STOP"
    INITIALIZE = "INITIALIZE"
    CLARIFICATION = "CLARIFICATION"
    UNKNOWN = "UNKNOWN"


class PlanAction(BaseModel):
    """Один вызов зарегистрированного skill."""

    model_config = ConfigDict(extra="forbid")

    skill: str
    parameters: dict[str, str] = Field(default_factory=dict)


class FixedPlan(BaseModel):
    """План, который можно исполнить без LLM."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    actions: list[PlanAction]
    clarification_question: str | None = None


def parse_fixed_plan(payload: Any) -> FixedPlan:
    """Разбирает JSON-план и отклоняет лишние поля."""
    return FixedPlan.model_validate(payload)


class PlanHost(Protocol):
    """Остановка в обход очереди. План не импортирует Application."""

    async def emergency_stop(self) -> StopResult:
        """Ставит latch через Safety и гасит скорость."""

    def announce(self, text: str) -> None:
        """Принимает фразу завершения. Голос может её произнести."""


def validate_fixed_plan(plan: FixedPlan, world: World) -> None:
    """Проверяет сочетание intent, skills реестра и ключей мира."""
    if plan.intent is Intent.ACTION and not plan.actions:
        raise DomainError("ACTION requires a non-empty action list")
    if plan.intent is Intent.CLARIFICATION and (
        plan.actions or not plan.clarification_question
    ):
        raise DomainError("CLARIFICATION requires a question and empty actions")
    if plan.intent is Intent.UNKNOWN:
        raise DomainError("UNKNOWN cannot be interpreted")
    if plan.intent is Intent.INITIALIZE and (
        len(plan.actions) != 1
        or plan.actions[0].skill != "warm_up"
        or plan.actions[0].parameters
        or plan.clarification_question
    ):
        raise DomainError("INITIALIZE requires only warm_up")
    if (
        any(action.skill == "warm_up" for action in plan.actions)
        and plan.intent is not Intent.INITIALIZE
    ):
        raise DomainError("warm_up requires intent INITIALIZE")
    if any(action.skill == "stop_robot" for action in plan.actions) and (
        plan.intent != Intent.STOP or len(plan.actions) != 1
    ):
        raise DomainError("stop_robot must be the only action in a STOP plan")
    registry = skill_registry()
    for action in plan.actions:
        spec = registry.get(action.skill)
        if spec is None:
            raise DomainError(f"unknown skill {action.skill}")
        keys = set(action.parameters)
        missing = spec.required - keys
        extra = keys - spec.required - spec.optional
        if missing or extra:
            raise DomainError(f"invalid parameters for {action.skill}")
        if action.skill == "inspect_area":
            area_id = action.parameters["area_id"]
            try:
                world.area(area_id)
            except DomainError as exc:
                raise DomainError(f"unknown area {area_id}") from exc
        if action.skill == "navigate_to_waypoint":
            waypoint_id = action.parameters["waypoint_id"]
            try:
                world.waypoint(waypoint_id)
            except DomainError as exc:
                raise DomainError(f"unknown waypoint {waypoint_id}") from exc


class _PlanCancelled(Exception):
    """Отмена шага. Это не ошибка домена: задачу помечает вызывающий код."""


async def run_fixed_plan(
    payload: Any,
    *,
    world: World,
    navigation: NavigationService,
    robot: RobotPort,
    bind_task: Callable[[UUID], None] | None = None,
    on_created: Callable[[Task], None] | None = None,
    hooks: RunObserver | None = None,
    host: PlanHost | None = None,
    description: str = "fixed plan",
    source: TaskSource = TaskSource.SYSTEM,
    request_id: UUID | None = None,
) -> Task | None:
    """Исполняет план движения. CLARIFICATION и INITIALIZE задачу не создают."""
    try:
        plan = parse_fixed_plan(payload)
        validate_fixed_plan(plan, world)
    except (ValidationError, DomainError):
        return None
    if plan.intent in {Intent.CLARIFICATION, Intent.INITIALIZE}:
        return None
    if plan.intent is Intent.STOP:
        if host is None:
            raise DomainError("нет исполнителя остановки")
        await host.emergency_stop()
        return None
    now = datetime.now(UTC)
    task = Task(
        description=description,
        created_at=now,
        steps=[StepRecord(skill=action.skill) for action in plan.actions],
        source=source,
        request_id=request_id if request_id is not None else uuid4(),
    )
    if on_created is not None:
        on_created(task)
    if bind_task is not None:
        bind_task(task.task_id)
    log_json(
        "application",
        "plan accepted",
        task_id=str(task.task_id),
        intent=plan.intent.value,
    )
    task.mark(TaskStatus.RUNNING, now=now)
    visits: list[VisitRecord] = []
    for index, action in enumerate(plan.actions):
        task.current_step = index
        task.steps[index].status = StepStatus.RUNNING
        try:
            await _run_action(
                action, world, navigation, robot, visits, hooks, host, task
            )
        except _PlanCancelled:
            finished = _finish_cancelled(task, index, visits)
            # Сама задача отмены уже не повторяет «Task cancelled».
            notify = None if action.skill == "cancel_current_task" else host
            return _log_terminal(finished, notify)
        except DomainError as error:
            return _log_terminal(_finish_failed(task, index, visits, str(error)), host)
        task.steps[index].status = StepStatus.COMPLETED
    task.result = TaskResult(visits=visits)
    task.mark(TaskStatus.COMPLETED, now=datetime.now(UTC))
    return _log_terminal(task, host)


async def _run_action(
    action: PlanAction,
    world: World,
    navigation: NavigationService,
    robot: RobotPort,
    visits: list[VisitRecord],
    hooks: RunObserver | None,
    host: PlanHost | None,
    task: Task,
) -> None:
    """Исполняет один skill. Следующий шаг начнётся только после возврата."""
    if action.skill == "inspect_area":
        await _inspect_area(
            world,
            navigation,
            robot,
            action.parameters["area_id"],
            visits,
            hooks,
            task,
        )
        return
    if action.skill == "return_to_base":
        await _go(navigation, world.base_waypoint_id, hooks)
        await _remember_visit(robot, world.base_waypoint_id, visits, hooks, task)
        return
    if action.skill == "navigate_to_waypoint":
        await _go(navigation, action.parameters["waypoint_id"], hooks)
        await _remember_visit(
            robot, action.parameters["waypoint_id"], visits, hooks, task
        )
        return
    if action.skill == "stop_robot":
        if host is None:
            raise DomainError("нет исполнителя остановки")
        await host.emergency_stop()
        raise DomainError("EMERGENCY_STOP")
    if action.skill == "cancel_current_task":
        raise _PlanCancelled()
    if action.skill == "get_robot_state":
        await robot.get_state()
        return
    if action.skill == "get_battery_status":
        await robot.get_sensor_data("battery")
        return
    if action.skill == "get_task_status":
        return
    if action.skill == "warm_up":
        return
    raise DomainError(f"неизвестный skill {action.skill}")


async def _inspect_area(
    world: World,
    navigation: NavigationService,
    robot: RobotPort,
    area_id: str,
    visits: list[VisitRecord],
    hooks: RunObserver | None,
    task: Task,
) -> None:
    """Обходит точки области по порядку мира и записывает посещения."""
    for waypoint_id in world.area(area_id).waypoint_ids:
        await _go(navigation, waypoint_id, hooks)
        await _remember_visit(robot, waypoint_id, visits, hooks, task)


async def _go(
    navigation: NavigationService,
    waypoint_id: str,
    hooks: RunObserver | None,
) -> None:
    """Принимает command_id и ждёт терминальный результат, прежде чем идти дальше."""
    command_id = await navigation.start_to_waypoint(waypoint_id, hooks)
    launch = await navigation.get_navigation_status(command_id)
    result = await navigation.wait_navigation_result(command_id)
    if result.command_id != command_id or launch.command_id != command_id:
        raise DomainError("STALE_RESULT")
    if result.status is NavigationStatus.CANCELLED:
        raise _PlanCancelled()
    if result.status is not NavigationStatus.COMPLETED:
        raise DomainError(result.error_code or "NAVIGATION_FAILED")


async def _remember_visit(
    robot: RobotPort,
    waypoint_id: str,
    visits: list[VisitRecord],
    hooks: RunObserver | None,
    task: Task,
) -> None:
    """Пишет посещение в задачу до перехода к следующей точке."""
    await _record_visit(robot, waypoint_id, visits)
    task.result = TaskResult(visits=list(visits))
    if hooks is not None:
        hooks.on_visit(waypoint_id)


async def _record_visit(
    robot: RobotPort, waypoint_id: str, visits: list[VisitRecord]
) -> None:
    """Добавляет посещение с текущей позой и статусом LiDAR."""
    state = await robot.get_state()
    lidar = await robot.get_sensor_data("lidar")
    if not isinstance(lidar, LiDARReading):
        raise DomainError("ожидался LiDAR")
    visits.append(
        VisitRecord(waypoint_id=waypoint_id, pose=state.pose, lidar_status=lidar.status)
    )
    log_json(
        "application",
        "waypoint reached",
        waypoint_id=waypoint_id,
        x=state.pose.x,
        y=state.pose.y,
        theta=state.pose.theta,
        lidar_status=lidar.status.value,
    )


def _finish_failed(
    task: Task, index: int, visits: list[VisitRecord], error: str
) -> Task:
    """Помечает текущий шаг FAILED, хвост SKIPPED и сохраняет частичный отчёт."""
    task.steps[index].status = StepStatus.FAILED
    for later in task.steps[index + 1 :]:
        later.status = StepStatus.SKIPPED
    task.result = TaskResult(visits=visits)
    task.mark(TaskStatus.FAILED, now=datetime.now(UTC), error=error)
    return task


def terminal_notice(status: TaskStatus, error: str | None) -> str:
    """Собирает фразу завершения. В ответ команды она не входит."""
    if status is TaskStatus.COMPLETED:
        return "Task completed."
    if status is TaskStatus.CANCELLED:
        return "Task cancelled."
    if error:
        return f"Task failed. {error}"
    return "Task failed."


def _log_terminal(task: Task, host: PlanHost | None = None) -> Task:
    """Пишет терминальный статус и сохраняет фразу завершения в задаче."""
    task.notice = terminal_notice(task.status, task.error)
    log_json(
        "application",
        "task terminal",
        task_id=str(task.task_id),
        status=task.status.value,
        error=task.error,
    )
    if host is not None:
        host.announce(task.notice)
    return task


def _finish_cancelled(task: Task, index: int, visits: list[VisitRecord]) -> Task:
    """Помечает текущий шаг CANCELLED, хвост SKIPPED и задачу CANCELLED."""
    task.steps[index].status = StepStatus.CANCELLED
    for later in task.steps[index + 1 :]:
        later.status = StepStatus.SKIPPED
    task.result = TaskResult(visits=visits)
    task.mark(TaskStatus.CANCELLED, now=datetime.now(UTC))
    log_json("application", "cancel", task_id=str(task.task_id))
    return task
