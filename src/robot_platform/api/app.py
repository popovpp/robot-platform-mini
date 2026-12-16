"""Маршруты профиля core. Все они вызывают Application или его площадку."""

from __future__ import annotations

import asyncio
import resource
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.security import APIKeyHeader
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from robot_platform.agent.command import accept_command
from robot_platform.agent.planner import _request_prompt
from robot_platform.api.auth import HEADER_NAME, key_matches
from robot_platform.api.drive import (
    manual_step,
    release_waiting_tick,
    run_pacing,
    simulation_view,
    start_pacing,
)
from robot_platform.api.errors import (
    ApiError,
    bind_request_id,
    current_request_id,
    error_body,
    from_domain,
)
from robot_platform.api.report import build_report
from robot_platform.api.schemas import (
    API_ERRORS,
    AgentCommand,
    CommandBody,
    FaultBody,
    FaultRequest,
    HealthBody,
    MetricsBody,
    NavigationAccepted,
    NavigationRequest,
    PoseBody,
    RobotStateBody,
    SafetyResetBody,
    SensorsBody,
    SimulationStateBody,
    StopBody,
    TaskBody,
    VelocityBody,
    WorldBody,
)
from robot_platform.application.logging import log_json
from robot_platform.composition import ManualStack
from robot_platform.domain.errors import DomainError
from robot_platform.domain.geometry import Pose
from robot_platform.domain.task import TERMINAL, Task
from robot_platform.voice.lexicon import initial_prompt
from robot_platform.voice.session import startup_line

_MAP = Path(__file__).resolve().parent / "static" / "map.html"
_ROBOT = "inspection_robot_01"
_API_KEY_HEADER = APIKeyHeader(
    name=HEADER_NAME,
    scheme_name="ApiKey",
    description="Ключ ROBOT_PLATFORM_API_KEY из локального файла .env.",
    auto_error=False,
)
_PLAIN: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"text/plain": {"schema": {"type": "string"}}},
        "description": "Текст с переводами строк, как его видит модель.",
    }
}


@dataclass
class ApiRuntime:
    """Состояние HTTP-процесса: стек, готовность и лаг цикла."""

    stack: ManualStack
    api_key: str
    shutdown_budget_s: float
    map_path: Path
    ready: bool = False
    accepting: bool = True
    event_loop_lag_s: float = 0.0


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Ставит request_id и отклоняет запросы после начала остановки."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Проводит запрос или возвращает 503, если процесс уже останавливается."""
        bind_request_id(request.headers.get("x-request-id"))
        runtime = _runtime(request)
        if not runtime.accepting:
            return JSONResponse(
                status_code=503,
                content=error_body("SHUTTING_DOWN", "Процесс останавливается."),
            )
        response = await call_next(request)
        response.headers["X-Request-Id"] = current_request_id()
        return response


def create_app(
    stack: ManualStack,
    *,
    api_key: str,
    shutdown_budget_s: float = 10,
    map_path: Path | None = None,
) -> FastAPI:
    """Собирает API вокруг уже созданного стека и вооружает внешние часы."""
    if not api_key:
        raise ValueError("API key is empty")
    stack.gate.arm()
    runtime = ApiRuntime(
        stack=stack,
        api_key=api_key,
        shutdown_budget_s=shutdown_budget_s,
        map_path=_MAP if map_path is None else map_path,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Подключает робота и гасит движение при остановке сервера."""
        app.state.runtime = runtime
        runtime.accepting = True
        await stack.adapter.connect()
        runtime.ready = stack.model_ready
        if stack.scheduler is not None:
            stack.scheduler.start()
        if stack.voice is not None:
            await stack.voice.open()
        plan = None
        if stack.planner is not None:
            plan = await stack.planner.warm_up()
        if stack.voice is not None:
            line = startup_line(plan)
            if line is not None:
                await stack.voice.speak(line)
        stop = asyncio.Event()
        pace_task = asyncio.create_task(run_pacing(stack, stop))
        try:
            yield
        finally:
            runtime.accepting = False
            runtime.ready = False
            stack.gate.pacing = False
            stop.set()
            if stack.voice is not None:
                await stack.voice.close()
            await _stop_drive(runtime)
            stack.gate.wake_all()
            if not pace_task.done():
                pace_task.cancel()
            with suppress(asyncio.CancelledError):
                await pace_task
            await _stop_inference(runtime)

    app = FastAPI(
        title="Robot Platform",
        version="0.1.0",
        description=(
            "Профиль core: симулятор, Safety и задачи. "
            "Страница карты показывает площадку, чекбокс отказа LiDAR шлёт "
            "POST /api/v1/simulation/faults. "
            "Спецификация собрана из моделей этого процесса."
        ),
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    app.add_middleware(RequestIdMiddleware)
    app.include_router(_router())
    app.include_router(_pages())
    _install_handlers(app)
    return app


def _require_api_key(
    request: Request, presented: str | None = Security(_API_KEY_HEADER)
) -> None:
    """Отклоняет запрос, если заголовок X-API-Key не совпал с ключом процесса."""
    if not key_matches(presented, _runtime(request).api_key):
        raise ApiError(401, "UNAUTHORIZED", "Нужен ключ API.")


def _router() -> APIRouter:
    """Собирает маршруты §13. Каждый требует ключ из заголовка X-API-Key."""
    router = APIRouter(dependencies=[Depends(_require_api_key)], responses=API_ERRORS)

    @router.get("/api/v1/health", response_model=HealthBody, tags=["health"])
    def health() -> HealthBody:
        """Сообщает, что процесс жив."""
        return HealthBody(status="ok")

    @router.get("/api/v1/health/ready", response_model=HealthBody, tags=["health"])
    def ready(request: Request) -> HealthBody:
        """Готовность профиля. Файл карты на неё не влияет."""
        if not _runtime(request).ready:
            raise ApiError(503, "NOT_READY", "Профиль ещё не собран.")
        return HealthBody(status="ready")

    @router.get(
        "/api/v1/robots/{robot_id}/state",
        response_model=RobotStateBody,
        tags=["robot"],
    )
    def robot_state(robot_id: str, request: Request) -> RobotStateBody:
        """Возвращает снимок робота, latch и статус LiDAR."""
        stack = _require_robot(request, robot_id)
        state = stack.simulator.snapshot()
        return RobotStateBody(
            robot_id=state.robot_id,
            pose=PoseBody(x=state.pose.x, y=state.pose.y, theta=state.pose.theta),
            velocity=VelocityBody(
                linear=state.velocity.linear, angular=state.velocity.angular
            ),
            connected=state.connected,
            motion_state=state.motion_state.value,
            emergency_stopped=state.emergency_stopped,
            safety_reason=state.safety_reason,
            active_task_id=state.active_task_id,
            active_command_id=state.active_command_id,
            battery_percent=state.battery_percent,
            simulation_timestamp=state.simulation_timestamp,
            wall_timestamp=state.wall_timestamp,
            latched=stack.safety.latched,
            lidar_status=stack.simulator.lidar().status.value,
        )

    @router.get(
        "/api/v1/robots/{robot_id}/sensors",
        response_model=SensorsBody,
        tags=["robot"],
    )
    def robot_sensors(robot_id: str, request: Request) -> SensorsBody:
        """Возвращает последнее показание LiDAR и батареи."""
        stack = _require_robot(request, robot_id)
        return SensorsBody(
            lidar=stack.simulator.lidar(), battery=stack.simulator.battery()
        )

    @router.post(
        "/api/v1/robots/{robot_id}/navigation",
        response_model=NavigationAccepted,
        status_code=202,
        tags=["robot"],
    )
    async def navigate(
        robot_id: str, body: NavigationRequest, request: Request
    ) -> NavigationAccepted:
        """Принимает одну цель и не ждёт приезда."""
        stack = _require_robot(request, robot_id)
        if (body.target_waypoint_id is None) == (body.target_pose is None):
            raise ApiError(400, "BAD_REQUEST", "Нужна ровно одна цель.")
        pose = None
        if body.target_pose is not None:
            pose = Pose(
                x=body.target_pose.x,
                y=body.target_pose.y,
                theta=body.target_pose.theta,
            )
        task, command_id = await stack.application.open_navigation(
            waypoint_id=body.target_waypoint_id,
            pose=pose,
            request_id=_request_uuid(),
        )
        return NavigationAccepted(task_id=task.task_id, command_id=command_id)

    @router.post(
        "/api/v1/robots/{robot_id}/stop",
        response_model=StopBody,
        tags=["robot"],
    )
    async def stop(robot_id: str, request: Request) -> StopBody:
        """Ставит latch до шины событий и подтверждает нулевую скорость."""
        stack = _require_robot(request, robot_id)
        result = await stack.application.emergency_stop()
        await release_waiting_tick(stack)
        return StopBody(
            stop_requested=result.stop_requested,
            stop_confirmed=result.stop_confirmed,
            emergency_latched=result.emergency_latched,
            simulation_timestamp=result.simulation_timestamp,
            error_code=result.error_code,
        )

    @router.post(
        "/api/v1/robots/{robot_id}/safety/reset",
        response_model=SafetyResetBody,
        tags=["robot"],
    )
    def safety_reset(robot_id: str, request: Request) -> SafetyResetBody:
        """Снимает latch, если связь, датчик, скорость и корпус позволяют."""
        stack = _require_robot(request, robot_id)
        stack.application.reset()
        state = stack.simulator.snapshot()
        return SafetyResetBody(
            latched=stack.safety.latched, motion_state=state.motion_state.value
        )

    @router.post(
        "/api/v1/agent/command",
        response_model=CommandBody,
        tags=["agent"],
    )
    async def agent_command(
        body: AgentCommand, request: Request, response: Response
    ) -> CommandBody:
        """Принимает план. ACTION получает 202 и тот же pacing, что simulation/start."""
        stack = _runtime(request).stack

        def begin_motion() -> None:
            """Включает часы принятой задачи до выдачи права движения."""
            start_pacing(stack)

        accepted = await accept_command(
            stack,
            text=body.text,
            plan=body.plan,
            request_id=_request_uuid(),
            before_motion=begin_motion,
        )
        response.status_code = 200 if accepted.task is None else 202
        task_id = None if accepted.task is None else accepted.task.task_id
        return CommandBody(
            task_id=task_id,
            intent=accepted.intent,
            clarification_question=accepted.clarification_question,
            response=accepted.response,
        )

    @router.get(
        "/api/v1/agent/prompt",
        response_class=PlainTextResponse,
        responses=_PLAIN,
        tags=["agent"],
    )
    def agent_prompt(
        request: Request,
        text: str = Query(
            default="", description="Текст команды. Пустая строка допустима."
        ),
    ) -> PlainTextResponse:
        """Возвращает полный промпт планировщика для этой команды."""
        world = _runtime(request).stack.world
        return PlainTextResponse(_request_prompt(text, world))

    @router.get(
        "/api/v1/agent/recognition-vocabulary",
        response_class=PlainTextResponse,
        responses=_PLAIN,
        tags=["agent"],
    )
    def recognition_vocabulary(request: Request) -> PlainTextResponse:
        """Возвращает подсказку Whisper: словарь и примеры команд."""
        return PlainTextResponse(initial_prompt(_runtime(request).stack.world))

    @router.get("/api/v1/tasks/{task_id}", response_model=TaskBody, tags=["tasks"])
    def read_task(task_id: UUID, request: Request) -> TaskBody:
        """Возвращает задачу и шаблонный отчёт."""
        return _task_view(_require_task(request, task_id))

    @router.post(
        "/api/v1/tasks/{task_id}/cancel",
        response_model=TaskBody,
        tags=["tasks"],
    )
    async def cancel_task(task_id: UUID, request: Request) -> TaskBody:
        """Просит отмену. Повтор терминальной задачи результат не меняет."""
        stack = _runtime(request).stack
        task = _require_task(request, task_id)
        current = stack.application.task
        if current is not None and current.task_id == task.task_id:
            await stack.application.cancel_current_task()
        return _task_view(task)

    @router.post(
        "/api/v1/tasks/{task_id}/confirm",
        response_model=TaskBody,
        tags=["tasks"],
    )
    def confirm_task(task_id: UUID, request: Request) -> TaskBody:
        """На паузе помечает текущую задачу к возврату права движения."""
        _require_task(request, task_id)
        task = _runtime(request).stack.application.confirm_task(task_id)
        return _task_view(task)

    @router.post(
        "/api/v1/simulation/start",
        response_model=SimulationStateBody,
        tags=["simulation"],
    )
    def simulation_start(request: Request) -> SimulationStateBody:
        """Включает pacing в fast и realtime. manual по-прежнему ждёт step."""
        stack = _runtime(request).stack
        start_pacing(stack)
        return simulation_view(stack)

    @router.post(
        "/api/v1/simulation/pause",
        response_model=SimulationStateBody,
        tags=["simulation"],
    )
    def simulation_pause(request: Request) -> SimulationStateBody:
        """Замораживает время и позу и не завершает задачу."""
        stack = _runtime(request).stack
        stack.adapter.pause()
        return simulation_view(stack)

    @router.post(
        "/api/v1/simulation/step",
        response_model=SimulationStateBody,
        tags=["simulation"],
    )
    async def simulation_step(request: Request) -> SimulationStateBody:
        """Делает один tick manual. Это тот же tick, которого ждёт навигация."""
        stack = _runtime(request).stack
        await manual_step(stack)
        await _sample_lag(_runtime(request))
        return simulation_view(stack)

    @router.post(
        "/api/v1/simulation/reset",
        response_model=SimulationStateBody,
        tags=["simulation"],
    )
    def simulation_reset(request: Request) -> SimulationStateBody:
        """Сбрасывает площадку без активной задачи и без снятия latch."""
        stack = _runtime(request).stack
        stack.application.reset_simulation()
        return simulation_view(stack)

    @router.get(
        "/api/v1/simulation/state",
        response_model=SimulationStateBody,
        tags=["simulation"],
    )
    def simulation_state(request: Request) -> SimulationStateBody:
        """Возвращает режим, tick, время и паузу."""
        return simulation_view(_runtime(request).stack)

    @router.get(
        "/api/v1/simulation/world",
        response_model=WorldBody,
        tags=["simulation"],
    )
    def simulation_world(request: Request) -> WorldBody:
        """Отдаёт геометрию загруженного мира и радиус робота."""
        stack = _runtime(request).stack
        world = stack.world
        return WorldBody(
            world_id=world.world_id,
            name=world.name,
            width_m=world.width_m,
            height_m=world.height_m,
            base_waypoint_id=world.base_waypoint_id,
            obstacles=world.obstacles,
            restricted_zones=world.restricted_zones,
            waypoints=world.waypoints,
            areas=world.areas,
            robot_radius_m=stack.simulator.config.robot_radius_m,
        )

    @router.post(
        "/api/v1/simulation/faults",
        response_model=FaultBody,
        tags=["simulation"],
    )
    def simulation_fault(body: FaultRequest, request: Request) -> FaultBody:
        """Включает или снимает отказ датчика."""
        stack = _runtime(request).stack
        stack.adapter.set_sensor_fault(body.sensor_id, body.fault_type, body.enabled)
        return FaultBody(
            sensor_id=body.sensor_id,
            fault_type=body.fault_type,
            enabled=body.enabled,
        )

    @router.get("/api/v1/metrics", response_model=MetricsBody, tags=["metrics"])
    def metrics(request: Request) -> MetricsBody:
        """Снимок метрик процесса. В core очередь и время inference пустые."""
        runtime = _runtime(request)
        stack = runtime.stack
        scheduler = stack.scheduler
        inference_s = None if scheduler is None else scheduler.inference_s
        inference_queue_length = (
            None if scheduler is None else scheduler.inference_queue_length
        )
        inference_queue_wait_s = (
            None if scheduler is None else scheduler.inference_queue_wait_s
        )
        voice = stack.voice if stack.voice is not None and stack.voice.enabled else None
        current = stack.application.task
        active = None
        if current is not None and current.status not in TERMINAL:
            active = current.task_id
        rss_bytes, cpu_time_s = _process_usage()
        return MetricsBody(
            active_task_id=active,
            latched=stack.safety.latched,
            simulation_time=stack.simulator.simulation_time,
            last_tick_duration_s=stack.adapter.last_tick_duration_s,
            event_loop_lag_s=runtime.event_loop_lag_s,
            event_queue_length=len(stack.bus),
            inference_queue_length=inference_queue_length,
            inference_queue_wait_s=inference_queue_wait_s,
            inference_s=inference_s,
            asr_s=None if voice is None else voice.asr_s,
            tts_first_s=None if voice is None else voice.tts_first_s,
            tts_s=None if voice is None else voice.tts_s,
            barge_in_s=None if voice is None else voice.barge_in_s,
            rss_bytes=rss_bytes,
            cpu_time_s=cpu_time_s,
        )

    return router


def _pages() -> APIRouter:
    """Страница карты. Браузер открывает её без заголовка, ключ вводит на странице."""
    router = APIRouter()

    @router.get("/map", include_in_schema=False)
    def map_page(request: Request) -> FileResponse:
        """Отдаёт страницу карты. Чекбокс отказа LiDAR шлёт POST /api/v1/simulation/faults."""
        path = _runtime(request).map_path
        if not path.is_file():
            raise ApiError(404, "NOT_FOUND", "Страница карты не найдена.")
        return FileResponse(path, media_type="text/html; charset=utf-8")

    return router


def _install_handlers(app: FastAPI) -> None:
    """Переводит исключения в одно тело ошибки без traceback."""

    @app.exception_handler(ApiError)
    async def api_error(_request: Request, exc: ApiError) -> JSONResponse:
        """Отдаёт заранее выбранный статус и код."""
        return JSONResponse(
            status_code=exc.status,
            content=error_body(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(DomainError)
    async def domain_error(_request: Request, exc: DomainError) -> JSONResponse:
        """Переводит предметную ошибку в статус маршрута."""
        mapped = from_domain(exc)
        return JSONResponse(
            status_code=mapped.status,
            content=error_body(mapped.code, mapped.message, mapped.details),
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Схема запроса не сошлась."""
        return JSONResponse(
            status_code=422,
            content=error_body("VALIDATION", "Схема запроса неверна.", _issues(exc)),
        )

    @app.exception_handler(ValidationError)
    async def model_validation(_request: Request, exc: ValidationError) -> JSONResponse:
        """План или цель не прошли модель."""
        return JSONResponse(
            status_code=422,
            content=error_body("VALIDATION", "Схема запроса неверна.", _issues(exc)),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        """Чужой путь и прочие статусы Starlette получают то же тело."""
        code = "NOT_FOUND" if exc.status_code == 404 else "BAD_REQUEST"
        message = exc.detail if isinstance(exc.detail, str) else "Запрос отклонён."
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(code, message),
        )

    @app.exception_handler(Exception)
    async def internal(_request: Request, exc: Exception) -> JSONResponse:
        """Прячет traceback. В журнал уходит только тип ошибки."""
        log_json("api", "internal error", error=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content=error_body("INTERNAL", "Внутренняя ошибка."),
        )


def _runtime(request: Request) -> ApiRuntime:
    """Достаёт состояние процесса из приложения."""
    runtime = request.app.state.runtime
    if not isinstance(runtime, ApiRuntime):
        raise ApiError(500, "INTERNAL", "Внутренняя ошибка.")
    return runtime


def _require_robot(request: Request, robot_id: str) -> ManualStack:
    """Проверяет единственного робота среза."""
    stack = _runtime(request).stack
    if robot_id != stack.simulator.snapshot().robot_id:
        raise ApiError(404, "NOT_FOUND", "Неизвестный робот.")
    return stack


def _require_task(request: Request, task_id: UUID) -> Task:
    """Находит задачу или сообщает, что её нет."""
    task = _runtime(request).stack.application.get_task(task_id)
    if task is None:
        raise ApiError(404, "NOT_FOUND", "Неизвестная задача.")
    return task


def _task_view(task: Task) -> TaskBody:
    """Добавляет к задаче отчёт, не меняя саму задачу."""
    payload = task.model_dump(mode="json")
    payload["report"] = build_report(task).model_dump(mode="json")
    return TaskBody.model_validate(payload)


def _request_uuid() -> UUID | None:
    """Возвращает UUID запроса, если он уже лежит в контексте."""
    try:
        return UUID(current_request_id())
    except ValueError:
        return None


def _issues(exc: ValidationError | RequestValidationError) -> dict[str, Any]:
    """Оставляет из ошибки схемы только место и текст."""
    errors = []
    for item in exc.errors():
        location = ".".join(str(part) for part in item.get("loc", ()))
        errors.append({"loc": location, "msg": str(item.get("msg", ""))})
    return {"errors": errors}


async def _sample_lag(runtime: ApiRuntime) -> None:
    """Измеряет, как скоро цикл вернулся после уступки."""
    started = asyncio.get_running_loop().time()
    await asyncio.sleep(0)
    runtime.event_loop_lag_s = asyncio.get_running_loop().time() - started


async def _stop_inference(runtime: ApiRuntime) -> None:
    """Отменяет очередь и ждёт backend. Неуспевший вызов модель не выгружает."""
    scheduler = runtime.stack.scheduler
    if scheduler is None:
        return
    finished = await scheduler.shutdown(runtime.shutdown_budget_s)
    if not finished:
        log_json("inference", "SHUTDOWN_TIMEOUT")
        return
    manager = runtime.stack.manager
    if manager is not None:
        manager.close()


async def _stop_drive(runtime: ApiRuntime) -> None:
    """Останавливает робота и дожидается фоновой задачи в бюджете shutdown."""
    await runtime.stack.application.emergency_stop()
    drive = runtime.stack.application.drive
    if drive is None or drive.done():
        return
    drive.cancel()
    with suppress(asyncio.CancelledError, TimeoutError):
        await asyncio.wait_for(drive, runtime.shutdown_budget_s)


def _process_usage() -> tuple[int, float]:
    """Читает RSS и процессорное время через стандартную библиотеку."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss
    if sys.platform == "linux":
        rss *= 1024
    return int(rss), usage.ru_utime + usage.ru_stime
