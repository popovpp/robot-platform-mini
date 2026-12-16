"""Сервис навигации: принятие команды, шаги и один терминальный результат."""

from __future__ import annotations

import math
from dataclasses import dataclass
from uuid import UUID, uuid4

from robot_platform.application.control_gate import ControlGate
from robot_platform.application.logging import log_json
from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Point2D, Pose, VelocityCommand
from robot_platform.domain.navigation import (
    TERMINAL,
    NavigationGoal,
    NavigationResult,
    NavigationState,
    NavigationStatus,
)
from robot_platform.domain.robot import RobotState
from robot_platform.domain.sensors import LiDARReading
from robot_platform.domain.world import World
from robot_platform.navigation.controller import PathController
from robot_platform.navigation.grid import OccupancyGrid
from robot_platform.navigation.hooks import RunObserver
from robot_platform.robot.interfaces import MotionClock, MotionLease, RobotPort
from robot_platform.safety.guard import SafetyGuard
from robot_platform.simulator.config import NavigationConfig, SimulatorConfig

_MESSAGES = {
    "COLLISION": "корпус упёрся в препятствие",
    "LIDAR_FAILED": "LiDAR неисправен или устарел",
    "SAFETY_STOP": "движение запрещено блокировкой",
    "STOP_UNCONFIRMED": "остановка не подтверждена",
    "UNKNOWN_WAYPOINT": "неизвестная точка",
    "NO_PATH": "нет пути",
    "TIMEOUT": "точка не достигнута",
}


@dataclass
class _Session:
    """Один проезд: контроллер, накопленный путь и уже выданный результат."""

    command_id: UUID
    status: NavigationStatus
    hooks: RunObserver | None
    controller: PathController | None
    result: NavigationResult | None
    travelled: float
    duration: float
    previous: Pose
    held: bool
    waypoint_id: str
    regrant: bool = False


class NavigationService:
    """Принимает команду сразу и доводит её до одного терминального результата."""

    def __init__(
        self,
        world: World,
        navigation_config: NavigationConfig,
        simulator_config: SimulatorConfig,
        robot: RobotPort,
        clock: MotionClock,
        lease: MotionLease,
        safety: SafetyGuard,
        gate: ControlGate | None = None,
    ) -> None:
        """Собирает сетку один раз по миру и запасу корпуса."""
        self._world = world
        self._navigation = navigation_config
        self._simulator = simulator_config
        self._robot = robot
        self._clock = clock
        self._lease = lease
        self._safety = safety
        self._gate = gate if gate is not None else ControlGate()
        inflation = simulator_config.robot_radius_m + navigation_config.safety_margin_m
        self.grid = OccupancyGrid(world, navigation_config.resolution_m, inflation)
        self._sessions: dict[UUID, _Session] = {}
        self._next_tick_log = 1.0
        self._logged_time: float | None = None

    async def go_to_waypoint(
        self, waypoint_id: str, hooks: RunObserver | None = None
    ) -> NavigationResult:
        """Принимает точку и ждёт терминальный результат этой команды."""
        command_id = await self.start_to_waypoint(waypoint_id, hooks)
        return await self.wait_navigation_result(command_id)

    async def start_to_waypoint(
        self, waypoint_id: str, hooks: RunObserver | None = None
    ) -> UUID:
        """Открывает проезд к точке мира и сразу возвращает command_id."""
        goal = NavigationGoal(
            target_waypoint_id=waypoint_id,
            position_tolerance_m=self._navigation.position_tolerance_m,
            timeout_simulation_s=self._navigation.timeout_simulation_s,
        )
        return await self.start_navigation(goal, hooks)

    def make_goal(
        self, *, waypoint_id: str | None, pose: Pose | None
    ) -> NavigationGoal:
        """Собирает цель из точки или позы и пределов этого сервиса."""
        return NavigationGoal(
            target_waypoint_id=waypoint_id,
            target_pose=pose,
            position_tolerance_m=self._navigation.position_tolerance_m,
            timeout_simulation_s=self._navigation.timeout_simulation_s,
        )

    async def start_navigation(
        self, goal: NavigationGoal, hooks: RunObserver | None = None
    ) -> UUID:
        """Строит маршрут и возвращает command_id, не дожидаясь приезда.

        Завершённые проезды забываются здесь: повторный wait последней
        команды ещё видит её результат, следующая команда старый id стирает.
        """
        self._forget_finished()
        command_id = uuid4()
        state = await self._robot.get_state()
        located = self._target(goal)
        if located is None:
            code = "UNKNOWN_WAYPOINT" if goal.target_waypoint_id else "NO_PATH"
            message = (
                f"неизвестная точка {goal.target_waypoint_id}"
                if goal.target_waypoint_id
                else "у цели нет точки"
            )
            return self._reject(
                command_id,
                state,
                hooks,
                goal.target_waypoint_id or "",
                code,
                message,
            )
        target_x, target_y, label = located
        start = self.grid.cell_of(state.pose.x, state.pose.y)
        cells = self.grid.plan(start, self.grid.cell_of(target_x, target_y))
        if cells is None or not cells or self._route_blocked(cells):
            return self._reject(
                command_id,
                state,
                hooks,
                label,
                "NO_PATH",
                f"нет пути к {label}",
            )
        points = [self.grid.center(column, row) for column, row in cells]
        points.append(Point2D(x=target_x, y=target_y))
        controller = PathController(
            points,
            tolerance_m=self._navigation.position_tolerance_m,
            angular_kp=self._navigation.angular_kp,
            slowdown_m=self._navigation.goal_slowdown_m,
            max_linear_m_s=self._simulator.max_linear_m_s,
            max_angular_rad_s=self._simulator.max_angular_rad_s,
        )
        self._lease.grant(command_id)
        self._sessions[command_id] = _Session(
            command_id=command_id,
            status=NavigationStatus.ACTIVE,
            hooks=hooks,
            controller=controller,
            result=None,
            travelled=0.0,
            duration=0.0,
            previous=state.pose,
            held=False,
            waypoint_id=label,
        )
        self._log_command(command_id, label, NavigationStatus.ACTIVE)
        return command_id

    async def get_navigation_status(self, command_id: UUID) -> NavigationState:
        """Возвращает текущий статус уже принятой команды."""
        session = self._session(command_id)
        index = None if session.controller is None else session.controller.index
        code = None if session.result is None else session.result.error_code
        return NavigationState(
            command_id=command_id,
            status=session.status,
            route_index=index,
            error_code=code,
        )

    async def wait_navigation_result(self, command_id: UUID) -> NavigationResult:
        """Ждёт один терминальный результат. Повтор не продолжает движение."""
        session = self._session(command_id)
        if session.result is not None:
            return session.result
        limit = int(self._navigation.timeout_simulation_s / self._simulator.dt_s) * 2
        ticks = 0
        while (
            session.duration < self._navigation.timeout_simulation_s and ticks < limit
        ):
            ticks += 1
            if session.result is not None:
                return session.result
            if session.hooks is not None:
                session.hooks.on_tick()
                if session.hooks.should_cancel() and not self._safety.latched:
                    return await self.cancel_navigation(command_id)
            if session.result is not None:
                return session.result
            current = await self._robot.get_state()
            denial = self._denial(current)
            if denial is not None:
                return await self._finish_denied(session, current, denial)
            lidar_failure = await self._lidar_failure(current.simulation_timestamp)
            if lidar_failure is not None:
                current = await self._robot.get_state()
                return await self._finish_denied(session, current, lidar_failure)
            self._restore_lease(session)
            controller = session.controller
            if controller is None:
                return await self._finish_denied(session, current, "NO_PATH")
            controller.command(current.pose)
            if controller.holding and not controller.arrived:
                if not session.held:
                    await self._robot.set_velocity(_zero(), command_id)
                    await self._advance(session)
                    session.held = True
                    continue
                controller.release_next()
                session.held = False
                continue
            fresh = await self._robot.get_state()
            command = controller.command(fresh.pose)
            await self._robot.set_velocity(command, command_id)
            current = await self._advance(session)
            denial = self._denial(current)
            if denial is not None:
                return await self._finish_denied(session, current, denial)
            if (
                controller.arrived
                and current.velocity.linear == 0.0
                and current.velocity.angular == 0.0
            ):
                return await self._finish(
                    session,
                    _result(
                        command_id,
                        NavigationStatus.COMPLETED,
                        current.pose,
                        session.travelled,
                        session.duration,
                        None,
                        None,
                    ),
                    current,
                )
        current = await self._robot.get_state()
        return await self._finish(
            session,
            _result(
                command_id,
                NavigationStatus.FAILED,
                current.pose,
                session.travelled,
                session.duration,
                "TIMEOUT",
                f"точка {session.waypoint_id} не достигнута",
            ),
            current,
        )

    async def cancel_navigation(self, command_id: UUID) -> NavigationResult:
        """Останавливает эту команду и возвращает её результат."""
        session = self._session(command_id)
        if session.result is not None:
            return session.result
        stopped = await self._robot.stop()
        state = await self._robot.get_state()
        if not stopped.stop_confirmed:
            result = _denied(
                command_id,
                state.pose,
                session.travelled,
                session.duration,
                "STOP_UNCONFIRMED",
            )
        else:
            result = _result(
                command_id,
                NavigationStatus.CANCELLED,
                state.pose,
                session.travelled,
                session.duration,
                None,
                None,
            )
        log_json(
            "navigation",
            "cancel",
            command_id=str(command_id),
            status=result.status.value,
        )
        return await self._finish(session, result, state)

    def _reject(
        self,
        command_id: UUID,
        state: RobotState,
        hooks: RunObserver | None,
        waypoint_id: str,
        code: str,
        message: str,
    ) -> UUID:
        """Сохраняет отказ до первого шага и всё равно отдаёт command_id."""
        self._forget_finished()
        result = _result(
            command_id,
            NavigationStatus.FAILED,
            state.pose,
            0.0,
            0.0,
            code,
            message,
        )
        self._sessions[command_id] = _Session(
            command_id=command_id,
            status=NavigationStatus.FAILED,
            hooks=hooks,
            controller=None,
            result=result,
            travelled=0.0,
            duration=0.0,
            previous=state.pose,
            held=False,
            waypoint_id=waypoint_id,
        )
        self._log_command(command_id, waypoint_id, NavigationStatus.FAILED, code)
        return command_id

    def _route_blocked(self, cells: list[tuple[int, int]]) -> bool:
        """Истина, если клетка маршрута в запрете или в запасе корпуса."""
        return any(self.grid.blocked.get(cell, True) for cell in cells)

    def confirm_motion(self) -> None:
        """Помечает текущий проезд: после resume право вернётся тому же command_id."""
        for session in self._sessions.values():
            if session.result is None and session.status is NavigationStatus.ACTIVE:
                session.regrant = True

    def _restore_lease(self, session: _Session) -> None:
        """Заново выдаёт право помеченному проезду и снимает пометку."""
        if not session.regrant:
            return
        self._lease.grant(session.command_id)
        session.regrant = False

    def _forget_finished(self) -> None:
        """Убирает проезды, у которых результат уже сохранён."""
        finished = [
            command_id
            for command_id, session in self._sessions.items()
            if session.result is not None
        ]
        for command_id in finished:
            del self._sessions[command_id]

    def _session(self, command_id: UUID) -> _Session:
        """Находит проезд или сообщает, что такой команды нет."""
        session = self._sessions.get(command_id)
        if session is None:
            raise DomainError("неизвестная команда навигации")
        return session

    def _denial(self, state: RobotState) -> str | None:
        """Код отказа, если столкновение или latch уже зафиксированы."""
        if state.safety_reason == "collision":
            return "COLLISION"
        if state.emergency_stopped or self._safety.latched:
            if state.safety_reason == "lidar":
                return "LIDAR_FAILED"
            return "SAFETY_STOP"
        return None

    async def _lidar_failure(self, now: float) -> str | None:
        """Ставит latch и останавливает робота, если LiDAR нельзя использовать."""
        reading = await self._robot.get_sensor_data("lidar")
        if not isinstance(reading, LiDARReading):
            raise DomainError("ожидался LiDAR")
        if not self._safety.lidar_blocks(reading, now):
            return None
        self._safety.engage("lidar")
        await self._robot.stop()
        return "LIDAR_FAILED"

    def _target(self, goal: NavigationGoal) -> tuple[float, float, str] | None:
        """Возвращает координаты цели и подпись. None — цели нет."""
        if goal.target_waypoint_id is not None:
            try:
                waypoint = self._world.waypoint(goal.target_waypoint_id)
            except DomainError:
                return None
            return waypoint.x, waypoint.y, goal.target_waypoint_id
        pose = goal.target_pose
        if pose is None:
            return None
        return pose.x, pose.y, "pose"

    async def _advance(self, session: _Session) -> RobotState:
        """Делает один шаг часов и дописывает путь.

        Вооружённые ворота сами шаг не вызывают: его уже сделал внешний tick.
        """
        external = await self._gate.wait_turn()
        if not external:
            self._clock.step()
            await self._clock.pace()
        current = await self._robot.get_state()
        session.travelled += math.hypot(
            current.pose.x - session.previous.x,
            current.pose.y - session.previous.y,
        )
        session.previous = current.pose
        session.duration += self._simulator.dt_s
        await self._log_tick(current, session, final=False)
        return current

    async def _finish_denied(
        self, session: _Session, state: RobotState, code: str
    ) -> NavigationResult:
        """Закрывает проезд отказом Safety."""
        result = _denied(
            session.command_id,
            state.pose,
            session.travelled,
            session.duration,
            code,
        )
        return await self._finish(session, result, state)

    async def _finish(
        self, session: _Session, result: NavigationResult, state: RobotState
    ) -> NavigationResult:
        """Запоминает терминальный результат и пишет последний tick проезда."""
        session.result = result
        session.status = result.status
        if result.status in TERMINAL:
            await self._log_tick(state, session, final=True)
        return result

    async def _log_tick(
        self, state: RobotState, session: _Session, *, final: bool
    ) -> None:
        """Пишет одну строку маршрута на целую секунду симуляции и в конце проезда."""
        sim_time = state.simulation_timestamp
        crossed = sim_time + 1e-6 >= self._next_tick_log
        if not crossed and not final:
            return
        if self._logged_time is not None and abs(self._logged_time - sim_time) < 1e-9:
            if crossed:
                self._roll_log_mark(sim_time)
            return
        lidar = await self._robot.get_sensor_data("lidar")
        lidar_status = (
            lidar.status.value if isinstance(lidar, LiDARReading) else "UNKNOWN"
        )
        index = 0 if session.controller is None else session.controller.index
        log_json(
            "navigation",
            "tick",
            simulation_time=sim_time,
            task_id=None if state.active_task_id is None else str(state.active_task_id),
            command_id=str(session.command_id),
            route_index=index,
            x=state.pose.x,
            y=state.pose.y,
            theta=state.pose.theta,
            linear=state.velocity.linear,
            angular=state.velocity.angular,
            motion_state=state.motion_state.value,
            safety_reason=state.safety_reason,
            lidar_status=lidar_status,
        )
        self._logged_time = sim_time
        if crossed:
            self._roll_log_mark(sim_time)

    def _roll_log_mark(self, sim_time: float) -> None:
        """Сдвигает следующую секунду журнала, не увеличивая шаг симуляции."""
        while self._next_tick_log <= sim_time + 1e-6:
            self._next_tick_log += 1.0

    def _log_command(
        self,
        command_id: UUID,
        waypoint_id: str,
        status: NavigationStatus,
        error_code: str | None = None,
    ) -> None:
        """Пишет выдачу command_id в момент принятия, до первого шага."""
        log_json(
            "navigation",
            "command accepted",
            command_id=str(command_id),
            waypoint_id=waypoint_id,
            status=status.value,
            error_code=error_code,
        )


def _zero() -> VelocityCommand:
    """Нулевая команда скорости."""
    return VelocityCommand(linear=0.0, angular=0.0)


def _denied(
    command_id: UUID,
    pose: Pose,
    travelled: float,
    duration: float,
    code: str,
) -> NavigationResult:
    """Собирает FAILED с известным кодом политики Safety."""
    return _result(
        command_id,
        NavigationStatus.FAILED,
        pose,
        travelled,
        duration,
        code,
        _MESSAGES[code],
    )


def _result(
    command_id: UUID,
    status: NavigationStatus,
    pose: Pose,
    travelled: float,
    duration: float,
    code: str | None,
    message: str | None,
) -> NavigationResult:
    """Собирает терминальный результат проезда из уже посчитанных величин."""
    return NavigationResult(
        command_id=command_id,
        status=status,
        final_pose=pose,
        distance_travelled_m=travelled,
        duration_simulation_s=duration,
        error_code=code,
        error_message=message,
    )
