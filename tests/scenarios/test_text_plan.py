"""Тот же сценарий инспекции через текст. Модель подменена фиксированным JSON."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_platform.agent.command import accept_command
from robot_platform.agent.planner import TextPlanner
from robot_platform.api.app import create_app

_API_KEY = "test-key"
_KEY_HEADER = {"X-API-Key": _API_KEY}
from robot_platform.api.report import build_report
from robot_platform.application.fixed_plan import Intent
from robot_platform.application.platform import _RESPONSE
from robot_platform.composition import ManualStack, build_manual_stack
from robot_platform.domain.task import StepStatus, TaskStatus
from robot_platform.inference.config import SchedulerConfig
from robot_platform.inference.scheduler import Scheduler

ROOT = Path(__file__).resolve().parents[2]
_WING = json.loads(
    (ROOT / "configs" / "plans" / "inspect_eastern_wing.json").read_text(
        encoding="utf-8"
    )
)
_VISITS = [
    "eastern_entrance",
    "eastern_waypoint_1",
    "eastern_waypoint_2",
    "eastern_waypoint_3",
    "base",
]
_WARM = {
    "intent": "INITIALIZE",
    "actions": [{"skill": "warm_up", "parameters": {}}],
    "clarification_question": None,
}


class ScriptedBackend:
    """Отдаёт один и тот же JSON и считает вызовы."""

    def __init__(self, replies: list[str]) -> None:
        """Сохраняет ответы по порядку."""
        self._replies = list(replies)
        self.calls = 0

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Возвращает следующий заготовленный текст."""
        del prompt, max_tokens
        self.calls += 1
        return self._replies.pop(0)

    def close(self) -> None:
        """Подставной runtime нечего выгружать."""


def test_text_plan_visits_the_eastern_wing() -> None:
    """Текст проходит валидатор и обходит крыло тем же порядком, что фиксированный план."""
    backend = ScriptedBackend([json.dumps(_WING)])
    stack = _wired(backend)

    async def run() -> None:
        await stack.adapter.connect()
        accepted = await accept_command(
            stack,
            text="Inspect the eastern wing and return to base.",
            plan=None,
            request_id=uuid4(),
        )
        assert accepted.response == _RESPONSE[Intent.ACTION]
        assert accepted.task is not None
        drive = stack.application.drive
        assert drive is not None
        task = await drive
        assert task is not None
        assert task.status is TaskStatus.COMPLETED
        assert [item.waypoint_id for item in task.result.visits] == _VISITS
        report = build_report(task)
        assert report.partial is False
        assert report.error is None
        assert [item.lidar_status for item in report.visits] == ["OK"] * len(_VISITS)
        assert stack.scheduler is not None
        await stack.scheduler.shutdown(1)

    asyncio.run(run())
    assert backend.calls == 1


def test_text_plan_lidar_failure_keeps_a_partial_report() -> None:
    """Отказ после входа в крыло оставляет частичный отчёт и не сливает его с новой задачей."""
    failed = ScriptedBackend([json.dumps(_WING)])
    stack = _wired(failed)

    async def run() -> None:
        await stack.adapter.connect()

        def fail_at_entrance(waypoint_id: str) -> None:
            """Включает отказ LiDAR, когда вход уже записан."""
            if waypoint_id == "eastern_entrance":
                stack.simulator.set_lidar_failed(True)

        accepted = await accept_command(
            stack,
            text="Inspect the eastern wing and return to base.",
            plan=None,
            request_id=uuid4(),
            on_visit=fail_at_entrance,
        )
        assert accepted.task is not None
        drive = stack.application.drive
        assert drive is not None
        task = await drive
        assert task is not None
        assert task.status is TaskStatus.FAILED
        assert task.error == "LIDAR_FAILED"
        assert [item.waypoint_id for item in task.result.visits] == ["eastern_entrance"]
        assert task.steps[0].status is StepStatus.FAILED
        assert task.steps[1].status is StepStatus.SKIPPED
        report = build_report(task)
        assert report.partial is True
        assert report.error == "LIDAR_FAILED"
        assert stack.safety.latched
        assert stack.scheduler is not None
        await stack.scheduler.shutdown(1)

    asyncio.run(run())
    assert failed.calls == 1


def test_text_http_uses_the_model_only_without_a_plan() -> None:
    """Готовый plan модель не вызывает. Текст без plan вызывает её после прогрева."""
    backend = ScriptedBackend([json.dumps(_WARM), json.dumps(_WING)])
    stack = _wired(backend)
    app = create_app(stack, api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        supplied = client.post(
            "/api/v1/agent/command",
            json={"text": "готовый план", "plan": _WING},
        )
        assert supplied.status_code == 202
        assert supplied.json()["response"] == _RESPONSE[Intent.ACTION]
        assert backend.calls == 1
        task_id = supplied.json()["task_id"]
        client.post(f"/api/v1/tasks/{task_id}/cancel")
        for _ in range(100):
            status = client.get(f"/api/v1/tasks/{task_id}").json()["status"]
            if status in {"CANCELLED", "FAILED", "COMPLETED"}:
                break
            client.post("/api/v1/simulation/step")
        else:
            raise AssertionError("отмена не завершилась")
        asked = client.post(
            "/api/v1/agent/command",
            json={"text": "Inspect the eastern wing and return to base."},
        )
        assert asked.status_code == 202
        assert asked.json()["response"] == _RESPONSE[Intent.ACTION]
        assert backend.calls == 2
        metrics = client.get("/api/v1/metrics").json()
        assert metrics["inference_s"] is not None
        assert metrics["inference_queue_length"] == 0
        assert metrics["inference_queue_wait_s"] is not None


def test_two_bad_generations_do_not_create_a_task() -> None:
    """Прогрев и один неудачный ответ дают 400. Задачи нет."""
    backend = ScriptedBackend([json.dumps(_WARM), "не json"])
    stack = _wired(backend)
    app = create_app(stack, api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        response = client.post("/api/v1/agent/command", json={"text": "непонятно"})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "BAD_REQUEST"
        assert stack.application.tasks == []
    assert backend.calls == 2


def test_text_profile_without_model_is_alive_but_not_ready() -> None:
    """Нет модели: liveness 200, готовность 503, процесс в тесте не зависает на Uvicorn."""
    stack = replace(build_manual_stack(ROOT, mode="manual"), model_ready=False)
    app = create_app(stack, api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        assert client.get("/api/v1/health").status_code == 200
        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == 503
        assert ready.json()["error"]["code"] == "NOT_READY"


def _wired(backend: ScriptedBackend) -> ManualStack:
    """Собирает стек с подставным планировщиком и ручными часами."""
    stack = build_manual_stack(ROOT, mode="manual")
    scheduler = Scheduler(
        SchedulerConfig(
            max_concurrent_inference=1,
            queue_size=10,
            request_timeout_s=15,
        ),
        backend,
    )
    planner = TextPlanner(scheduler, stack.world, max_tokens=384, timeout_s=15)
    return replace(stack, planner=planner, scheduler=scheduler, model_ready=True)
