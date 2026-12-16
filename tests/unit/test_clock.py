"""Режимы часов: manual без ожидания, fast уступает циклу, realtime держит dt/N."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from robot_platform.api.drive import release_waiting_tick
from robot_platform.composition import build_manual_stack
from robot_platform.simulator.config import realtime_factor

ROOT = Path(__file__).resolve().parents[2]


def test_manual_takes_exact_steps_without_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """manual делает ровно N шагов и не вызывает asyncio.sleep."""

    async def forbidden(delay: float = 0) -> None:
        """Падает, если режим manual всё же уснул."""
        del delay
        raise AssertionError("manual не должен ждать")

    monkeypatch.setattr(asyncio, "sleep", forbidden)

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        await stack.adapter.connect()
        for _ in range(3):
            stack.adapter.step()
            await stack.adapter.pace()
        assert stack.simulator.simulation_time == pytest.approx(0.15)
        assert stack.simulator.config.dt_s == pytest.approx(0.05)

    asyncio.run(run())


def test_fast_yields_without_waiting_for_the_wall_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fast крутит шаги и периодически отдаёт управление event loop."""
    calls: list[float] = []
    real_sleep = asyncio.sleep

    async def spy(delay: float = 0) -> None:
        """Запоминает задержку и всё же уступает циклу."""
        calls.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", spy)

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        stack.simulator.config = stack.simulator.config.model_copy(
            update={"mode": "fast"}
        )
        await stack.adapter.connect()
        for _ in range(20):
            stack.adapter.step()
            await stack.adapter.pace()
        assert stack.simulator.simulation_time == pytest.approx(1.0)
        assert calls == [0]

    asyncio.run(run())


def test_realtime_keeps_dt_when_the_step_is_late() -> None:
    """Опоздание не растягивает dt: симуляция отстаёт от стенных часов."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        stack.simulator.config = stack.simulator.config.model_copy(
            update={"mode": "realtime"}
        )
        await stack.adapter.connect()
        started = time.monotonic()
        for _ in range(2):
            stack.adapter.step()
            await stack.adapter.pace()
        elapsed = time.monotonic() - started
        assert stack.simulator.simulation_time == pytest.approx(0.1)
        assert stack.simulator.config.dt_s == pytest.approx(0.05)
        assert elapsed >= 0.09
        stack.adapter._tick_mark = time.monotonic() - 1
        before = time.monotonic()
        await stack.adapter.pace()
        assert time.monotonic() - before < 0.04
        stack.adapter.step()
        assert stack.simulator.simulation_time == pytest.approx(0.15)

    asyncio.run(run())


def test_realtime_factor_reads_a_positive_integer_suffix() -> None:
    """realtime_N — целое N от 1 до 10. Ноль, 11, дробь и чужие имена множителя не дают."""
    assert realtime_factor("realtime") == 1
    assert realtime_factor("realtime_1") == 1
    assert realtime_factor("realtime_5") == 5
    assert realtime_factor("realtime_8") == 8
    assert realtime_factor("realtime_10") == 10
    assert realtime_factor("realtime_0") is None
    assert realtime_factor("realtime_11") is None
    assert realtime_factor("realtime_5.5") is None
    assert realtime_factor("realtime_") is None
    assert realtime_factor("fast") is None
    assert realtime_factor("manual") is None


def test_realtime_factor_waits_dt_divided_by_n(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """realtime_5 просит сон dt/5 и не ждёт, если такт уже опоздал."""
    calls: list[float] = []
    real_sleep = asyncio.sleep

    async def spy(delay: float = 0) -> None:
        """Запоминает запрошенную паузу и не ждёт стенные часы."""
        calls.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", spy)

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        stack.simulator.config = stack.simulator.config.model_copy(
            update={"mode": "realtime_5"}
        )
        await stack.adapter.connect()
        stack.adapter.step()
        stack.adapter._tick_mark = time.monotonic()
        await stack.adapter.pace()
        assert stack.simulator.simulation_time == pytest.approx(0.05)
        assert calls == pytest.approx([0.01], abs=1e-4)
        calls.clear()
        stack.adapter._tick_mark = time.monotonic() - 1
        await stack.adapter.pace()
        assert calls == []

    asyncio.run(run())


def test_a_claimed_tick_is_not_stepped_twice() -> None:
    """Пока тик занят, второй проход не сдвигает симуляцию."""

    async def run() -> None:
        stack = build_manual_stack(ROOT, mode="manual")
        stack.gate.arm()
        await stack.adapter.connect()
        waiter = asyncio.create_task(stack.gate.wait_turn())
        await asyncio.sleep(0)
        entered = asyncio.Event()
        held = asyncio.Event()

        async def owner() -> None:
            """Забирает ход и держит его, пока второй проход не убедится в номере tick."""
            assert stack.gate.claim() is not None
            stack.adapter.step()
            entered.set()
            await held.wait()
            stack.gate.release()

        job = asyncio.create_task(owner())
        await entered.wait()
        ticks = stack.adapter.tick_count
        stop = asyncio.create_task(release_waiting_tick(stack))
        await asyncio.sleep(0)
        assert stack.adapter.tick_count == ticks
        held.set()
        await stop
        await job
        assert await waiter
        assert stack.adapter.tick_count == ticks

    asyncio.run(run())
