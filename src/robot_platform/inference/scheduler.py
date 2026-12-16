"""Один слот inference. Отмена ожидающего запроса поток backend не убивает."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from robot_platform.domain.errors import InferenceUnavailable
from robot_platform.inference.backend import TextBackend
from robot_platform.inference.config import SchedulerConfig

PRIORITY_ASR = 0
PRIORITY_TTS = 1
PRIORITY_LLM = 2
PRIORITY_DIAGNOSTICS = 3


@dataclass
class _Job:
    """Ожидающий вызов. Меньший priority исполняется раньше."""

    priority: int
    seq: int
    work: Callable[[], Any]
    deadline: float
    future: asyncio.Future[Any]
    enqueued_at: float


class Scheduler:
    """Очередь с одним исполнителем. Следующая модель не стартует поверх текущей."""

    def __init__(self, config: SchedulerConfig, backend: TextBackend) -> None:
        """Запоминает лимиты и backend. Цикл стартует отдельно, на живом event loop."""
        self._queue_size = config.queue_size
        self._backend = backend
        self._pending: list[_Job] = []
        self._seq = 0
        self._waiting = 0
        self._busy = False
        self._closed = False
        self._worker: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self.inference_s: float | None = None
        self.inference_queue_wait_s: float | None = None

    def start(self) -> None:
        """Поднимает цикл очереди. Повторный вызов новый цикл не создаёт."""
        if self._closed or self._worker is not None:
            return
        self._worker = asyncio.create_task(self._run(), name="inference-scheduler")

    @property
    def inference_queue_length(self) -> int:
        """Число запросов, которые ещё не вошли в слот."""
        return self._waiting

    async def submit(
        self,
        prompt: str,
        *,
        max_tokens: int,
        priority: int,
        deadline: float,
    ) -> str:
        """Ставит текстовый вызов модели в общую очередь."""
        backend = self._backend
        text = await self.run(
            lambda: backend.complete(prompt, max_tokens=max_tokens),
            priority=priority,
            deadline=deadline,
        )
        if not isinstance(text, str):
            raise InferenceUnavailable("модель вернула не текст")
        return text

    async def run(
        self,
        work: Callable[[], Any],
        *,
        priority: int,
        deadline: float,
    ) -> Any:
        """Ставит синхронную работу в единственный слот и ждёт её результат."""
        loop = asyncio.get_running_loop()
        if self._closed:
            raise InferenceUnavailable("планировщик остановлен")
        if deadline <= loop.time():
            raise InferenceUnavailable("время планирования истекло")
        if self._waiting + int(self._busy) >= self._queue_size:
            raise InferenceUnavailable("очередь inference переполнена")
        future: asyncio.Future[Any] = loop.create_future()
        job = _Job(
            priority,
            self._seq,
            work,
            deadline,
            future,
            time.perf_counter(),
        )
        self._seq += 1
        self._pending.append(job)
        self._waiting += 1
        self._wake.set()
        try:
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=deadline - loop.time(),
            )
        except TimeoutError as exc:
            self._abandon(job)
            raise InferenceUnavailable("время планирования истекло") from exc
        except asyncio.CancelledError:
            self._abandon(job)
            raise

    async def shutdown(self, budget_s: float) -> bool:
        """Отменяет очередь и ждёт текущий backend. False значит SHUTDOWN_TIMEOUT.

        Поток вызова не прерывается. Модель при False не выгружается.
        """
        self._closed = True
        for job in list(self._pending):
            self._pending.remove(job)
            self._waiting -= 1
            if not job.future.done():
                job.future.set_exception(InferenceUnavailable("планировщик остановлен"))
        self._wake.set()
        if self._worker is None:
            return True
        try:
            await asyncio.wait_for(asyncio.shield(self._worker), budget_s)
        except TimeoutError:
            return False
        return True

    def drop_pending(self, *, priority: int | None = None) -> None:
        """Снимает ещё не начатые вызовы. Идущий backend доигрывает сам.

        priority оставляет заявки другого приоритета в очереди.
        """
        for job in list(self._pending):
            if priority is not None and job.priority != priority:
                continue
            self._abandon(job)
        self._wake.set()

    async def _run(self) -> None:
        """Исполняет по одному вызову, пока процесс не закроет очередь."""
        while True:
            job = self._pop()
            if job is None:
                if self._closed:
                    return
                await self._wake.wait()
                self._wake.clear()
                continue
            await self._execute(job)

    def _pop(self) -> _Job | None:
        """Снимает самый приоритетный ожидающий вызов."""
        if not self._pending:
            return None
        self._pending.sort(key=lambda item: (item.priority, item.seq))
        job = self._pending.pop(0)
        self._waiting -= 1
        return job

    async def _execute(self, job: _Job) -> None:
        """Держит слот, пока работа не вернётся, даже если ожидающий уже ушёл."""
        if job.future.cancelled() or job.future.done():
            return
        if job.deadline <= asyncio.get_running_loop().time():
            if not job.future.done():
                job.future.set_exception(
                    InferenceUnavailable("время планирования истекло")
                )
            return
        self.inference_queue_wait_s = time.perf_counter() - job.enqueued_at
        self._busy = True
        started = time.perf_counter()
        work = asyncio.create_task(asyncio.to_thread(job.work))
        try:
            text = await asyncio.shield(work)
        except asyncio.CancelledError:
            await asyncio.shield(work)
            raise
        except Exception as exc:  # noqa: BLE001
            self.inference_s = time.perf_counter() - started
            if not job.future.done():
                job.future.set_exception(exc)
            return
        else:
            self.inference_s = time.perf_counter() - started
            if not job.future.done():
                job.future.set_result(text)
        finally:
            if work.done():
                self._busy = False

    def _abandon(self, job: _Job) -> None:
        """Снимает вызов с очереди. Уже начатый backend доигрывает сам."""
        if job in self._pending:
            self._pending.remove(job)
            self._waiting -= 1
        if not job.future.done():
            job.future.cancel()
