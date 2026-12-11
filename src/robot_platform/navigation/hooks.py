"""Наблюдатель исполнения маршрута. Навигация через него не знает Application."""

from __future__ import annotations

from typing import Protocol


class RunObserver(Protocol):
    """События control tick, отмены и посещения точки."""

    def on_tick(self) -> None:
        """Сообщает о начале очередного шага управления."""

    def should_cancel(self) -> bool:
        """Просит остановить движение без аварийного latch."""

    def on_visit(self, waypoint_id: str) -> None:
        """Сообщает, что точка уже записана в отчёт задачи."""
