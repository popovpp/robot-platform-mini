"""Приём текстовой команды: готовый план, местная отмена или генерация."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

from robot_platform.application.platform import AcceptedCommand
from robot_platform.composition import ManualStack
from robot_platform.domain.errors import DomainError, InferenceUnavailable
from robot_platform.domain.task import TaskStatus
from robot_platform.voice.route import command_kind

_MOTION = {"ACTION"}
_TERMINAL = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}


async def accept_command(
    stack: ManualStack,
    *,
    text: str,
    plan: dict[str, Any] | None,
    request_id: UUID | None,
    before_motion: Callable[[], None] | None = None,
    on_visit: Callable[[str], None] | None = None,
) -> AcceptedCommand:
    """Возвращает принятую команду. Поле plan обходит модель.

    Фразы отмены и снятия блокировки в модель не идут.
    Latch, возникший за время генерации, не даёт зарегистрировать движение.
    """
    if plan is None and command_kind(text) == "cancel":
        return await _cancel_current(stack)
    if plan is None and command_kind(text) == "unlock":
        return _unlock(stack)
    if plan is None:
        if stack.planner is None:
            raise InferenceUnavailable("В профиле core нет планировщика.")
        payload = await stack.planner.plan(text)
    else:
        payload = plan
    intent = payload.get("intent") if isinstance(payload, dict) else None
    if stack.safety.latched and intent in _MOTION:
        raise DomainError("MOTION_LATCHED")
    return await stack.application.open_command(
        payload,
        description=text,
        request_id=request_id,
        before_motion=before_motion,
        on_visit=on_visit,
    )


async def _cancel_current(stack: ManualStack) -> AcceptedCommand:
    """Просит отмену активной задачи и возвращает её. Новую задачу не открывает."""
    task = await stack.application.cancel_current_task()
    if task is None or task.status in _TERMINAL:
        return AcceptedCommand(None, "CANCEL", None, None)
    return AcceptedCommand(task, "CANCEL", None, "Task cancelled.")


def _unlock(stack: ManualStack) -> AcceptedCommand:
    """Снимает блокировку stop. План и новая задача не создаются."""
    notice = stack.application.unlock()
    return AcceptedCommand(None, "UNLOCK", None, notice)
