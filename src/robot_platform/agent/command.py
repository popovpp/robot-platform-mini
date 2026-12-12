"""Приём текстовой команды: готовый план или две генерации, затем Application."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

from robot_platform.application.platform import AcceptedCommand
from robot_platform.composition import ManualStack
from robot_platform.domain.errors import DomainError, InferenceUnavailable

_MOTION = {"ACTION", "CONTROL"}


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

    Latch, возникший за время генерации, не даёт зарегистрировать движение.
    """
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
