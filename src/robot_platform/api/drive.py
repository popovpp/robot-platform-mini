"""Один control tick и pacing. Навигация ждёт именно этот шаг."""

from __future__ import annotations

import asyncio

from robot_platform.api.errors import ApiError
from robot_platform.api.schemas import SimulationStateBody
from robot_platform.application.control_gate import ControlGate
from robot_platform.application.platform import Application
from robot_platform.composition import ManualStack
from robot_platform.simulator.config import realtime_factor


async def flush_drive(
    application: Application, gate: ControlGate, turn_before: int
) -> None:
    """Отдаёт цикл исполнителю, пока он снова не встанет на tick или не закончит."""
    for _ in range(1000):
        drive = application.drive
        if drive is None or drive.done():
            return
        if gate.waiting and gate.turn > turn_before:
            return
        await asyncio.sleep(0)


async def manual_step(stack: ManualStack) -> None:
    """Продвигает manual на один tick. В других режимах это ошибка."""
    if stack.simulator.config.mode != "manual":
        raise ApiError(409, "MODE_CONFLICT", "step доступен только в режиме manual")
    if stack.simulator.paused:
        return
    gate = stack.gate
    if gate.waiting:
        turn = gate.turn
        stack.adapter.step()
        await stack.adapter.pace()
        gate.release()
        await flush_drive(stack.application, gate, turn)
        return
    stack.adapter.step()
    await stack.adapter.pace()


def start_pacing(stack: ManualStack) -> None:
    """В manual только готовит ход. fast, realtime и realtime_N начинают pacing."""
    if stack.simulator.paused:
        stack.adapter.resume()
    mode = stack.simulator.config.mode
    if mode == "fast" or realtime_factor(mode) is not None:
        stack.gate.pacing = True
        return
    if mode == "manual":
        stack.gate.pacing = False
        return
    raise ApiError(400, "BAD_REQUEST", "неизвестный режим часов")


async def release_waiting_tick(stack: ManualStack) -> None:
    """Делает tick, которого уже ждёт навигация, чтобы она увидела остановку."""
    gate = stack.gate
    if not gate.waiting or stack.simulator.paused:
        await asyncio.sleep(0)
        return
    turn = gate.turn
    stack.adapter.step()
    await stack.adapter.pace()
    gate.release()
    await flush_drive(stack.application, gate, turn)


async def run_pacing(stack: ManualStack, stop: asyncio.Event) -> None:
    """Крутит fast или realtime, только пока навигация просит очередной tick."""
    while not stop.is_set():
        if not stack.gate.pacing:
            await asyncio.sleep(0.01)
            continue
        await stack.gate.wait_demand()
        if stop.is_set() or not stack.gate.pacing or not stack.gate.waiting:
            continue
        if stack.simulator.paused:
            await asyncio.sleep(0.01)
            continue
        turn = stack.gate.turn
        stack.adapter.step()
        await stack.adapter.pace()
        stack.gate.release()
        await flush_drive(stack.application, stack.gate, turn)


def simulation_view(stack: ManualStack) -> SimulationStateBody:
    """Собирает режим, номер tick, время и паузу."""
    return SimulationStateBody(
        mode=stack.simulator.config.mode,
        tick=stack.adapter.tick_count,
        simulation_time=stack.simulator.simulation_time,
        paused=stack.simulator.paused,
        pacing=stack.gate.pacing,
    )
