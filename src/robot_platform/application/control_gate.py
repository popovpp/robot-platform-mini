"""Внешний control tick. В тестах навигация шагает сама, в API — нет."""

from __future__ import annotations

import asyncio


class ControlGate:
    """Один ожидающий шаг управления. Второй интегратор сюда не входит."""

    def __init__(self) -> None:
        """Готовит закрытые ворота. Пока они не вооружены, ход внутренний."""
        self.armed = False
        self.pacing = False
        self._waiting = False
        self._turn = 0
        self._proceed = asyncio.Event()
        self._demand = asyncio.Event()

    def arm(self) -> None:
        """Включает внешний tick. Навигация больше не вызывает шаг сама."""
        self.armed = True

    @property
    def waiting(self) -> bool:
        """Истина, пока навигация стоит перед одним control tick."""
        return self._waiting

    @property
    def turn(self) -> int:
        """Номер ожидания. Растёт, когда навигация просит следующий tick."""
        return self._turn

    async def wait_turn(self) -> bool:
        """Ждёт внешний шаг. False значит, что шаг делает вызывающий код."""
        if not self.armed:
            return False
        self._turn += 1
        self._proceed.clear()
        self._waiting = True
        self._demand.set()
        try:
            await self._proceed.wait()
        finally:
            self._waiting = False
        return True

    def release(self) -> None:
        """Отпускает навигацию после уже выполненного tick."""
        self._demand.clear()
        self._proceed.set()

    async def wait_demand(self) -> None:
        """Ждёт, пока навигация попросит следующий tick."""
        await self._demand.wait()

    def wake_all(self) -> None:
        """Будит ожидающих при остановке процесса."""
        self._demand.set()
        self._proceed.set()
