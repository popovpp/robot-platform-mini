"""Операции среза: план, отмена, аварийная остановка и reset."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from robot_platform.adapters.simulator_adapter import SimulatorAdapter
from robot_platform.application.fixed_plan import (
    FixedPlan,
    Intent,
    _finish_cancelled,
    _finish_failed,
    _log_terminal,
    _record_visit,
    parse_fixed_plan,
    run_fixed_plan,
    validate_fixed_plan,
)
from robot_platform.application.logging import log_json
from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Pose
from robot_platform.domain.navigation import NavigationStatus
from robot_platform.domain.robot import StopResult
from robot_platform.domain.task import (
    TERMINAL,
    StepRecord,
    StepStatus,
    Task,
    TaskResult,
    TaskSource,
    TaskStatus,
    VisitRecord,
)
from robot_platform.domain.world import World
from robot_platform.navigation.service import NavigationService
from robot_platform.safety.guard import SafetyGuard

_TASK_JOURNAL = 32

_RESPONSE = {
    Intent.ACTION: "Task accepted.",
    Intent.CLARIFICATION: "Clarifying question.",
    Intent.STOP: "Immediate stop.",
    Intent.INITIALIZE: "Warming up the model.",
}
UNLOCK_NOTICE = "Lock released."
LIDAR_NOTICE = "Lidar failed."


@dataclass(frozen=True)
class AcceptedCommand:
    """Ответ на команду, которая движение не ждёт до конца."""

    task: Task | None
    intent: str
    clarification_question: str | None
    response: str | None = None


def spoken_for(accepted: AcceptedCommand) -> str:
    """Текст, который произносит гарнитура. Уточнение говорит сам вопрос."""
    if (
        accepted.intent == Intent.CLARIFICATION.value
        and accepted.clarification_question
    ):
        return accepted.clarification_question
    return accepted.response or ""


def _accepted(plan: FixedPlan, task: Task | None = None) -> AcceptedCommand:
    """Собирает ответ: фраза берётся по intent, вопрос остаётся в своём поле."""
    question = (
        plan.clarification_question if plan.intent is Intent.CLARIFICATION else None
    )
    return AcceptedCommand(task, plan.intent.value, question, _RESPONSE[plan.intent])


class Application:
    """Одна активная задача движения. Reset задачу не создаёт и старую не чинит."""

    def __init__(
        self,
        world: World,
        adapter: SimulatorAdapter,
        navigation: NavigationService,
        safety: SafetyGuard,
    ) -> None:
        """Связывает мир, робота, навигацию и Safety одним процессом."""
        self._world = world
        self._adapter = adapter
        self._navigation = navigation
        self._safety = safety
        self.task: Task | None = None
        self.tasks: list[Task] = []
        self.cancel_requested = False
        self._on_tick: Callable[[], None] | None = None
        self._on_visit: Callable[[str], None] | None = None
        self._drive: asyncio.Task[Task | None] | None = None
        self._announce: Callable[[str], None] | None = None
        self._safety.set_lidar_listener(self._note_lidar_failure)

    async def submit_command(
        self,
        payload: Any,
        *,
        on_tick: Callable[[], None] | None = None,
        on_visit: Callable[[str], None] | None = None,
    ) -> Task | None:
        """Исполняет план. Второй ACTION при занятом движении получает TASK_CONFLICT."""
        if self.motion_conflict(payload) == "TASK_CONFLICT":
            raise DomainError("TASK_CONFLICT")
        self.cancel_requested = False
        self._on_tick = on_tick
        self._on_visit = on_visit
        try:
            return await run_fixed_plan(
                payload,
                world=self._world,
                navigation=self._navigation,
                robot=self._adapter,
                on_created=self.bind_new_task,
                hooks=self,
                host=self,
            )
        finally:
            self._on_tick = None
            self._on_visit = None

    @property
    def drive(self) -> asyncio.Task[Task | None] | None:
        """Фоновое исполнение HTTP. Пока его нет, план идёт внутри submit_command."""
        return self._drive

    async def open_command(
        self,
        payload: Any,
        *,
        description: str,
        request_id: UUID | None = None,
        before_motion: Callable[[], None] | None = None,
        on_visit: Callable[[str], None] | None = None,
        source: TaskSource = TaskSource.API,
    ) -> AcceptedCommand:
        """Принимает план и для ACTION возвращает задачу до приезда.

        Неверный план поднимает ValidationError или DomainError, а не молчит.
        Стоящий latch отклоняет ACTION до записи задачи.
        before_motion вызывается после проверки и до выдачи права движения.
        """
        if self.motion_conflict(payload) == "TASK_CONFLICT":
            raise DomainError("TASK_CONFLICT")
        plan = parse_fixed_plan(payload)
        validate_fixed_plan(plan, self._world)
        if plan.intent is Intent.STOP:
            await self.emergency_stop()
        if plan.intent is not Intent.ACTION:
            return _accepted(plan)
        if self._safety.latched:
            raise DomainError("MOTION_LATCHED")
        if on_visit is not None:
            self._on_visit = on_visit
        if before_motion is not None:
            before_motion()
        ready = asyncio.Event()
        holder: dict[str, Task] = {}

        def on_created(task: Task) -> None:
            """Кладёт задачу в журнал в тот же ход, что и её создание."""
            self.bind_new_task(task)
            holder["task"] = task
            ready.set()

        self.cancel_requested = False
        drive = asyncio.create_task(
            run_fixed_plan(
                payload,
                world=self._world,
                navigation=self._navigation,
                robot=self._adapter,
                on_created=on_created,
                hooks=self,
                host=self,
                description=description,
                source=source,
                request_id=request_id,
            )
        )
        self._remember_drive(drive)
        await asyncio.wait_for(ready.wait(), timeout=5)
        task = holder["task"]
        phrase = _RESPONSE[plan.intent]
        log_json(
            "application",
            phrase,
            request_id=request_id,
            task_id=task.task_id,
            response=phrase,
        )
        return _accepted(plan, task)

    async def open_navigation(
        self,
        *,
        waypoint_id: str | None,
        pose: Pose | None,
        request_id: UUID | None = None,
    ) -> tuple[Task, UUID]:
        """Открывает одну навигационную задачу и сразу отдаёт оба идентификатора.

        Задача занимает робота до построения маршрута. Второй запрос в этом
        окне получает TASK_CONFLICT. Срыв построения завершает ту же задачу.
        Неизвестная точка отклоняется до записи задачи.
        """
        if waypoint_id is not None:
            try:
                self._world.waypoint(waypoint_id)
            except DomainError as exc:
                raise DomainError(f"unknown waypoint {waypoint_id}") from exc
        if self._busy():
            raise DomainError("TASK_CONFLICT")
        now = datetime.now(UTC)
        skill = (
            "navigate_to_waypoint" if waypoint_id is not None else "navigate_to_pose"
        )
        task = Task(
            description=skill,
            created_at=now,
            source=TaskSource.API,
            steps=[StepRecord(skill=skill)],
        )
        if request_id is not None:
            task.request_id = request_id
        self.bind_new_task(task)
        task.mark(TaskStatus.RUNNING, now=now)
        self.cancel_requested = False
        goal = self._navigation.make_goal(waypoint_id=waypoint_id, pose=pose)
        try:
            command_id = await self._navigation.start_navigation(goal, self)
        except asyncio.CancelledError:
            _log_terminal(_finish_failed(task, 0, [], "CANCELLED"), self)
            raise
        except Exception as exc:
            _log_terminal(_finish_failed(task, 0, [], str(exc)), self)
            raise
        drive = asyncio.create_task(self._drive_direct(task, command_id, waypoint_id))
        self._remember_drive(drive)
        await asyncio.sleep(0)
        return task, command_id

    def get_task(self, task_id: UUID) -> Task | None:
        """Ищет задачу в хвосте журнала. После выхода процесса журнала нет."""
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def reset_simulation(self) -> None:
        """Возвращает площадку к старту. Активную задачу и latch не трогает."""
        if self._busy():
            raise DomainError("TASK_ACTIVE")
        self._adapter.reset_simulation(keep_emergency=self._safety.latched)

    async def cancel_current_task(self) -> Task | None:
        """Просит отмену активной задачи. Повтор терминальной ничего не меняет."""
        task = self.task
        if task is None or task.status in TERMINAL:
            return task
        self.request_cancel()
        return task

    def confirm_task(self, task_id: UUID) -> Task:
        """Помечает текущую задачу: после resume навигатор вернёт ей право движения."""
        current = self.task
        if (
            current is None
            or current.task_id != task_id
            or current.status is not TaskStatus.RUNNING
        ):
            raise DomainError("CONFIRM_REFUSED")
        if not self._adapter.paused:
            raise DomainError("NOT_PAUSED")
        self._navigation.confirm_motion()
        return current

    def request_cancel(self) -> None:
        """Ставит флаг отмены, который навигация видит на следующем tick."""
        self.cancel_requested = True

    async def emergency_stop(self) -> StopResult:
        """Ставит latch и только потом подтверждает остановку."""
        self._safety.engage("emergency_stop")
        return await self._adapter.stop()

    def reset(self) -> None:
        """Снимает latch. Статус прежней задачи и список задач не меняет."""
        self._safety.reset()

    def unlock(self) -> str:
        """Снимает latch команды stop и пишет уведомление. Задачу не создаёт."""
        self.reset()
        log_json("application", UNLOCK_NOTICE, response=UNLOCK_NOTICE)
        return UNLOCK_NOTICE

    def motion_conflict(self, payload: Any) -> str | None:
        """Возвращает TASK_CONFLICT, если ACTION просит уже занятое движение."""
        try:
            plan = parse_fixed_plan(payload)
            validate_fixed_plan(plan, self._world)
        except (ValidationError, DomainError):
            return None
        if plan.intent.value == "ACTION" and self._busy():
            return "TASK_CONFLICT"
        return None

    def on_tick(self) -> None:
        """Передаёт tick сценарию, если он подписан."""
        if self._on_tick is not None:
            self._on_tick()

    def should_cancel(self) -> bool:
        """Истина, пока текущую задачу просят остановить без latch."""
        return self.cancel_requested

    def on_visit(self, waypoint_id: str) -> None:
        """Передаёт посещение сценарию, если он подписан."""
        if self._on_visit is not None:
            self._on_visit(waypoint_id)

    def announce(self, text: str) -> None:
        """Передаёт фразу завершения голосу, если сессия её слушает."""
        if self._announce is not None:
            self._announce(text)

    def _note_lidar_failure(self) -> None:
        """Пишет фразу отказа LiDAR и передаёт её голосу."""
        log_json("application", LIDAR_NOTICE, response=LIDAR_NOTICE)
        self.announce(LIDAR_NOTICE)

    def bind_new_task(self, task: Task) -> None:
        """Кладёт задачу в журнал до первого tick, чтобы второй ACTION увидел занятость.

        Незавершённые задачи остаются. Терминальных хранится не больше журнала,
        текущая задача из этого хвоста не выпадает.
        """
        self.task = task
        self.tasks.append(task)
        self._trim_tasks()
        self._adapter.set_task(task.task_id)

    def _trim_tasks(self) -> None:
        """Оставляет незавершённые задачи и хвост терминальных длины журнала."""
        overflow = sum(item.status in TERMINAL for item in self.tasks) - _TASK_JOURNAL
        if overflow <= 0:
            return
        drop: list[int] = []
        for index, item in enumerate(self.tasks):
            if overflow <= 0:
                break
            if item.status not in TERMINAL or item is self.task:
                continue
            drop.append(index)
            overflow -= 1
        if not drop:
            return
        skip = set(drop)
        self.tasks = [
            item for index, item in enumerate(self.tasks) if index not in skip
        ]

    def _remember_drive(self, drive: asyncio.Task[Task | None]) -> None:
        """Запоминает фоновое исполнение и пишет необработанное исключение."""
        self._drive = drive

        def done(job: asyncio.Task[Task | None]) -> None:
            """Не даёт исключению фона пропасть без строки журнала."""
            if job.cancelled():
                return
            error = job.exception()
            if error is not None:
                log_json("application", "drive failed", error=type(error).__name__)

        drive.add_done_callback(done)

    async def _drive_direct(
        self, task: Task, command_id: UUID, waypoint_id: str | None
    ) -> Task:
        """Доводит уже принятую навигацию до терминального статуса задачи."""
        try:
            result = await self._navigation.wait_navigation_result(command_id)
        except DomainError as error:
            return _log_terminal(_finish_failed(task, 0, [], str(error)), self)
        if result.status is NavigationStatus.CANCELLED:
            return _log_terminal(_finish_cancelled(task, 0, []), self)
        if result.status is not NavigationStatus.COMPLETED:
            return _log_terminal(
                _finish_failed(task, 0, [], result.error_code or "NAVIGATION_FAILED"),
                self,
            )
        visits: list[VisitRecord] = []
        if waypoint_id is not None:
            await _record_visit(self._adapter, waypoint_id, visits)
            self.on_visit(waypoint_id)
        task.steps[0].status = StepStatus.COMPLETED
        task.result = TaskResult(visits=visits)
        task.mark(TaskStatus.COMPLETED, now=datetime.now(UTC))
        return _log_terminal(task, self)

    def _busy(self) -> bool:
        """Движение занято, пока задача ещё не в терминальном статусе."""
        task = self.task
        if task is None:
            return False
        return task.status not in TERMINAL
