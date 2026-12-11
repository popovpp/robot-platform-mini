"""Событие платформы: стенное время обязательно, время симуляции — когда оно есть."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class PlatformEvent(BaseModel):
    """Одно событие журнала. Публикация не должна менять уже применённое состояние."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: UUID
    name: str
    wall_timestamp: datetime
    simulation_timestamp: float | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


class EventSink(Protocol):
    """Куда guard и адаптер отдают уже случившееся событие."""

    def publish(self, event: PlatformEvent) -> None:
        """Кладёт событие в журнал. Вызов не ждёт подписчика."""
