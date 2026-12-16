"""Адаптер симулятора к порту робота. A* и задачи здесь не живут."""

from __future__ import annotations

import asyncio
import time
from uuid import UUID

from robot_platform.adapters.safety_port import SimulatorView
from robot_platform.domain.errors import DomainError
from robot_platform.domain.events import EventSink
from robot_platform.domain.geometry import VelocityCommand
from robot_platform.domain.robot import MotionState, RobotState, StopResult
from robot_platform.domain.sensors import SensorReading
from robot_platform.safety.config import SafetyConfig
from robot_platform.safety.guard import SafetyGuard
from robot_platform.simulator.config import realtime_factor
from robot_platform.simulator.engine import Simulator


class SimulatorAdapter:
    """Переводит вызовы порта в операции симулятора и проводит порядок одного tick."""

    def __init__(
        self,
        simulator: Simulator,
        safety_config: SafetyConfig,
        sink: EventSink | None = None,
    ) -> None:
        """Собирает guard через порт площадки, без прямой связи guard и класса симулятора."""
        self._simulator = simulator
        self._safety = SafetyGuard(safety_config, SimulatorView(simulator), sink)
        self._tick_mark = time.monotonic()
        self._fast_ticks = 0
        self.tick_count = 0
        self.last_tick_duration_s = 0.0

    @property
    def safety(self) -> SafetyGuard:
        """Возвращает guard, собранный вместе с адаптером."""
        return self._safety

    async def connect(self) -> None:
        """Подключает виртуального робота."""
        self._simulator.connect()

    async def disconnect(self) -> None:
        """Сразу обнуляет команду и скорость. Поза старой команды больше не едет."""
        simulator = self._simulator
        simulator.connected = False
        simulator.lease_id = None
        simulator.active_command_id = None
        simulator.command = VelocityCommand(linear=0.0, angular=0.0)
        simulator.velocity = VelocityCommand(linear=0.0, angular=0.0)
        simulator.motion_state = MotionState.DISCONNECTED

    async def get_state(self) -> RobotState:
        """Возвращает снимок симулятора."""
        return self._simulator.snapshot()

    async def set_velocity(self, command: VelocityCommand, command_id: UUID) -> None:
        """Передаёт скорость, если latch и LiDAR это разрешают."""
        moving = command.linear != 0.0 or command.angular != 0.0
        blocked = self._safety.latched or self._simulator.emergency_stopped
        if moving and blocked:
            return
        stale = self._safety.lidar_blocks(
            self._simulator.lidar(), self._simulator.simulation_time
        )
        if moving and stale:
            self._safety.engage("lidar")
            return
        self._simulator.apply_command(command, command_id)

    async def stop(self) -> StopResult:
        """Обнуляет скорость и подтверждает остановку только по факту нуля."""
        confirmed = self._simulator.stop()
        return StopResult(
            stop_requested=True,
            stop_confirmed=confirmed,
            emergency_latched=self._safety.latched,
            simulation_timestamp=self._simulator.simulation_time,
            error_code=None if confirmed else "STOP_UNCONFIRMED",
        )

    async def get_sensor_data(self, sensor_id: str) -> SensorReading:
        """Возвращает LiDAR или батарею."""
        if sensor_id == "lidar":
            return self._simulator.lidar()
        if sensor_id == "battery":
            return self._simulator.battery()
        raise DomainError(f"неизвестный датчик {sensor_id}")

    def grant(self, command_id: UUID) -> None:
        """Назначает единственного владельца ненулевой скорости."""
        self._simulator.grant(command_id)

    def set_task(self, task_id: UUID | None) -> None:
        """Записывает активную задачу в снимок робота."""
        self._simulator.set_task(task_id)

    def set_sensor_fault(self, sensor_id: str, fault_type: str, enabled: bool) -> None:
        """Меняет список отказов. Снятие даёт новое измерение и SensorRecovered."""
        self._simulator.set_sensor_fault(sensor_id, fault_type, enabled)
        if not enabled:
            self._safety.note_sensor_recovered(sensor_id)

    @property
    def paused(self) -> bool:
        """Истина, пока симуляция заморожена."""
        return self._simulator.paused

    def pause(self) -> None:
        """Замораживает время симуляции и позу."""
        self._simulator.pause()

    def resume(self) -> None:
        """Снимает паузу и аннулирует старое право движения."""
        self._simulator.resume()

    def reset_simulation(self, *, keep_emergency: bool) -> None:
        """Сбрасывает площадку и счётчик tick. Latch решает вызывающий код."""
        self._simulator.reset_simulation(keep_emergency=keep_emergency)
        self.tick_count = 0
        self.last_tick_duration_s = 0.0

    def step(self) -> None:
        """Проводит один tick в порядке ТЗ: проверка, затем поза, затем время."""
        started = time.monotonic()
        before = self._simulator.simulation_time
        self._tick_mark = started
        if self._simulator.paused:
            self.last_tick_duration_s = time.monotonic() - started
            return
        self._safety.before_tick()
        self._simulator.tick()
        self._safety.after_tick()
        if self._simulator.simulation_time > before + 1e-12:
            self.tick_count += 1
        self.last_tick_duration_s = time.monotonic() - started

    async def pace(self) -> None:
        """manual не ждёт. fast уступает циклу. realtime и realtime_N держат dt/N."""
        mode = self._simulator.config.mode
        if mode == "fast":
            self._fast_ticks += 1
            if self._fast_ticks % 20 == 0:
                await asyncio.sleep(0)
            return
        factor = realtime_factor(mode)
        if factor is not None:
            elapsed = time.monotonic() - self._tick_mark
            remain = self._simulator.config.dt_s / factor - elapsed
            if remain > 0:
                await asyncio.sleep(remain)
