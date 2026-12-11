"""Ограниченная шина. Переполнение вытесняет старое событие и сразу возвращает управление."""

from __future__ import annotations

from collections import deque

from robot_platform.application.logging import log_json
from robot_platform.domain.events import PlatformEvent


class EventBus:
    """Очередь событий с потолком. STOP не ждёт места в этой очереди."""

    def __init__(self, max_size: int = 16) -> None:
        """Готовит пустую очередь заданной вместимости."""
        self.max_size = max_size
        self.dropped = 0
        self._events: deque[PlatformEvent] = deque()

    def publish(self, event: PlatformEvent) -> None:
        """Записывает событие. При переполнении забывает самое старое и не блокируется."""
        if len(self._events) >= self.max_size:
            self._events.popleft()
            self.dropped += 1
        self._events.append(event)
        log_json(
            "events",
            event.name,
            event_id=str(event.event_id),
            simulation_timestamp=event.simulation_timestamp,
            **event.attributes,
        )

    def __len__(self) -> int:
        """Возвращает число событий, которые ещё лежат в очереди."""
        return len(self._events)

    def snapshot(self) -> tuple[PlatformEvent, ...]:
        """Возвращает копию очереди на текущий момент."""
        return tuple(self._events)
