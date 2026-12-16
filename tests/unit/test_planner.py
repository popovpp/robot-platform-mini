"""Планировщик текста: один запрос и отказ после неудачного JSON."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from robot_platform.agent.command import accept_command
from robot_platform.agent.planner import TextPlanner
from robot_platform.application.fixed_plan import Intent
from robot_platform.application.platform import _RESPONSE
from robot_platform.composition import ManualStack, build_manual_stack
from robot_platform.domain.errors import DomainError, InferenceUnavailable, PlanRejected
from robot_platform.domain.task import TaskStatus
from robot_platform.inference.backend import TextBackend
from robot_platform.inference.config import SchedulerConfig
from robot_platform.inference.scheduler import Scheduler

ROOT = Path(__file__).resolve().parents[2]

_HOP = {
    "intent": "ACTION",
    "actions": [
        {"skill": "navigate_to_waypoint", "parameters": {"waypoint_id": "near_base"}},
        {"skill": "return_to_base", "parameters": {}},
    ],
    "clarification_question": None,
}


class ScriptedBackend:
    """Отдаёт заранее заготовленные ответы и помнит промпты."""

    def __init__(self, replies: list[str], *, delay_s: float = 0) -> None:
        """Сохраняет очередь ответов."""
        self._replies = list(replies)
        self.delay_s = delay_s
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Возвращает следующий текст. Пустая очередь даёт пустую строку."""
        del max_tokens
        self.prompts.append(prompt)
        if self.delay_s:
            time.sleep(self.delay_s)
        if not self._replies:
            return ""
        return self._replies.pop(0)

    def close(self) -> None:
        """Закрывать нечего."""


def test_wrong_intent_is_logged_with_the_allowed_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Недопустимый intent пишется в журнал вместе со списком допустимых."""
    bad = json.dumps(
        {
            "intent": "ACTON",
            "actions": [],
            "clarification_question": None,
        }
    )
    backend = ScriptedBackend([bad])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)

    with caplog.at_level("INFO", logger="robot_platform.agent"):
        asyncio.run(run())
    logged = " ".join(str(getattr(record, "fields", {})) for record in caplog.records)
    assert "invalid intent 'ACTON'" in logged
    assert (
        "Allowed intents: ACTION, STOP, INITIALIZE, CLARIFICATION, UNKNOWN." in logged
    )


def test_invalid_plan_is_rejected_after_one_generation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Неудачный JSON не уходит на второй запрос, ошибка пишется в журнал."""
    bad = json.dumps(
        {
            "intent": "ACTION",
            "actions": [{"skill": "inspect_wing", "parameters": {}}],
            "clarification_question": None,
        }
    )
    backend = ScriptedBackend([bad, json.dumps(_HOP)])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)

    with caplog.at_level("INFO", logger="robot_platform.agent"):
        asyncio.run(run())
    assert len(backend.prompts) == 1
    assert any(
        "unknown skill inspect_wing" in str(getattr(record, "fields", {}))
        for record in caplog.records
    )


def test_prompts_name_parameter_placeholders_and_expected_keys() -> None:
    """Промпт даёт плейсхолдеры. Неверный JSON отклоняется одним запросом."""
    bad = json.dumps(
        {
            "intent": "ACTION",
            "actions": [
                {"skill": "inspect_area", "parameters": {"area": "eastern_wing"}},
                {"skill": "return_to_base", "parameters": {}},
            ],
            "clarification_question": None,
        }
    )
    good = json.dumps(
        {
            "intent": "ACTION",
            "actions": [
                {
                    "skill": "inspect_area",
                    "parameters": {"area_id": "eastern_wing"},
                },
                {"skill": "return_to_base", "parameters": {}},
            ],
            "clarification_question": None,
        }
    )
    backend = ScriptedBackend([bad, good])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await planner.plan("Inspect the eastern wing and return to base.")
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    assert len(backend.prompts) == 1
    first = backend.prompts[0]
    assert '{"area_id": "<area>"}' in first
    assert '{"waypoint_id": "<waypoint>"}' in first
    assert '{"task_id": "<id>"}' in first
    assert "other skills: parameters {}" in first
    assert "intent must be one of ACTION, INITIALIZE, CLARIFICATION, UNKNOWN." in first
    assert "Never add navigate_to_waypoint before or after inspect_area" in first
    assert '"area_id": "eastern_wing"' not in first


def test_two_failures_reject_the_plan() -> None:
    """Один неудачный ответ не оставляет задачу и не запрашивает модель снова."""
    bad = "это не json"
    backend = ScriptedBackend([bad, bad])
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        stack_with_planner = _with_planner(stack, planner, scheduler)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await accept_command(
                    stack_with_planner,
                    text="иди",
                    plan=None,
                    request_id=None,
                )
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    assert stack.application.task is None
    assert len(backend.prompts) == 1


def test_unknown_intent_is_rejected_without_a_retry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """UNKNOWN отклоняется одним запросом, ошибка попадает в журнал."""
    unknown = json.dumps(
        {"intent": "UNKNOWN", "actions": [], "clarification_question": None}
    )
    backend = ScriptedBackend([unknown, json.dumps(_HOP)])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)

    with caplog.at_level("INFO", logger="robot_platform.agent"):
        asyncio.run(run())
    assert len(backend.prompts) == 1
    assert any(
        "UNKNOWN cannot be interpreted" in str(getattr(record, "fields", {}))
        for record in caplog.records
    )


def test_action_stop_robot_is_rejected_without_a_retry() -> None:
    """ACTION и stop_robot отклоняются одним запросом."""
    bad = json.dumps(
        {
            "intent": "ACTION",
            "actions": [{"skill": "stop_robot", "parameters": {}}],
            "clarification_question": None,
        }
    )
    stopped = json.dumps(
        {
            "intent": "STOP",
            "actions": [{"skill": "stop_robot", "parameters": {}}],
            "clarification_question": None,
        }
    )
    backend = ScriptedBackend([bad, stopped])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await planner.plan("Stop the robot immediately.")
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    assert len(backend.prompts) == 1


def test_warm_up_logs_its_start_and_finish(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Прогрев пишет заметные строки начала и завершения."""
    ready = json.dumps(
        {
            "intent": "INITIALIZE",
            "actions": [{"skill": "warm_up", "parameters": {}}],
            "clarification_question": None,
        }
    )
    backend = ScriptedBackend([ready])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            plan = await planner.warm_up()
        finally:
            await scheduler.shutdown(1)
        assert plan is not None
        assert plan["intent"] == "INITIALIZE"

    with caplog.at_level("INFO", logger="robot_platform.agent"):
        asyncio.run(run())
    messages = [record.getMessage() for record in caplog.records]
    assert "=== прогрев начат ===" in messages
    assert "=== прогрев завершён ===" in messages
    assert any(
        getattr(record, "fields", {}).get("status") == "ok" for record in caplog.records
    )


def test_initialize_is_accepted_without_a_second_generation() -> None:
    """Верный INITIALIZE возвращается сразу, второй запрос не уходит."""
    ready = json.dumps(
        {
            "intent": "INITIALIZE",
            "actions": [{"skill": "warm_up", "parameters": {}}],
            "clarification_question": None,
        }
    )
    backend = ScriptedBackend([ready, json.dumps(_HOP)])

    async def run() -> dict[str, object]:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            return await planner.plan("Warm up")
        finally:
            await scheduler.shutdown(1)

    payload = asyncio.run(run())
    assert payload["intent"] == "INITIALIZE"
    assert len(backend.prompts) == 1


def test_invalid_initialize_is_rejected_without_a_retry() -> None:
    """Неверный INITIALIZE не вызывает ремонт и наружу из прогрева не выходит."""
    bad = json.dumps(
        {"intent": "INITIALIZE", "actions": [], "clarification_question": None}
    )
    backend = ScriptedBackend([bad, bad])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await planner.plan("Warm up")
            await planner.warm_up()
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    assert len(backend.prompts) == 2


def test_two_unknown_replies_reject_the_plan() -> None:
    """Ответ UNKNOWN отклоняется одним запросом и задачу не создаёт."""
    unknown = json.dumps(
        {"intent": "UNKNOWN", "actions": [], "clarification_question": None}
    )
    backend = ScriptedBackend([unknown, unknown])
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        wired = _with_planner(stack, planner, scheduler)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await accept_command(
                    wired,
                    text="абракадабра",
                    plan=None,
                    request_id=None,
                )
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    assert stack.application.task is None
    assert len(backend.prompts) == 1


def test_markdown_fence_is_accepted_once() -> None:
    """Единственное ограждение снимается, вторая генерация не нужна."""
    fenced = "```json\n" + json.dumps(_HOP) + "\n```"
    backend = ScriptedBackend([fenced])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            payload = await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)
        assert payload == _HOP

    asyncio.run(run())
    assert len(backend.prompts) == 1


def test_seventh_action_is_rejected_and_can_be_repaired(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """План длиннее шести действий отклоняется одним запросом, ошибка в журнале."""
    too_long = {
        "intent": "ACTION",
        "actions": [
            {
                "skill": "navigate_to_waypoint",
                "parameters": {"waypoint_id": "near_base"},
            }
            for _ in range(7)
        ],
        "clarification_question": None,
    }
    backend = ScriptedBackend([json.dumps(too_long), json.dumps(_HOP)])

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            with pytest.raises(PlanRejected, match="не прошёл проверку"):
                await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)

    with caplog.at_level("INFO", logger="robot_platform.agent"):
        asyncio.run(run())
    assert len(backend.prompts) == 1
    assert any(
        "more than 6 actions" in str(getattr(record, "fields", {}))
        for record in caplog.records
    )


def test_shared_budget_skips_the_repair_when_time_is_gone() -> None:
    """Общий бюджет кончается на первой генерации: второй вызов не начинается."""
    backend = ScriptedBackend(["нет"], delay_s=0.3)

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=0.05)
        try:
            with pytest.raises(InferenceUnavailable):
                await planner.plan("не успеет")
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    assert len(backend.prompts) == 1


def test_latch_during_inference_does_not_register_motion() -> None:
    """STOP не ждёт модель, а вернувшийся ACTION при latch задачу не создаёт."""

    class Hold:
        """Первый ответ ждёт, пока тест поставит latch."""

        def __init__(self) -> None:
            """Готовит защёлку потока."""
            self.release = threading.Event()
            self.entered = threading.Event()

        def complete(self, prompt: str, *, max_tokens: int) -> str:
            """Блокируется до release и затем отдаёт короткий план."""
            del prompt, max_tokens
            self.entered.set()
            self.release.wait()
            return json.dumps(_HOP)

        def close(self) -> None:
            """Выгружать нечего."""

    backend = Hold()
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        await stack.adapter.connect()
        planner, scheduler = _planner(backend, timeout_s=5)
        wired = _with_planner(stack, planner, scheduler)
        job = asyncio.create_task(
            accept_command(
                wired,
                text="Navigate to near base and return to base.",
                plan=None,
                request_id=None,
            )
        )
        await asyncio.to_thread(backend.entered.wait)
        started = time.monotonic()
        await stack.application.emergency_stop()
        assert time.monotonic() - started < 0.2
        backend.release.set()
        with pytest.raises(DomainError, match="MOTION_LATCHED"):
            await job
        await scheduler.shutdown(1)

    asyncio.run(run())
    assert stack.application.task is None
    assert stack.application.tasks == []


def test_cancel_phrase_stops_the_running_task_without_the_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Набранная отмена гасит текущую поездку. Модель эту фразу не видит."""
    backend = ScriptedBackend([json.dumps(_HOP)])
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        await stack.adapter.connect()
        stack.gate.arm()
        planner, scheduler = _planner(backend, timeout_s=5)
        wired = _with_planner(stack, planner, scheduler)
        try:
            started = await accept_command(
                wired,
                text="go to near base",
                plan=_HOP,
                request_id=None,
            )
            assert started.task is not None
            cancelled = await accept_command(
                wired,
                text="Cancel, current task.",
                plan=None,
                request_id=None,
            )
            assert cancelled.task is started.task
            assert cancelled.response == "Task cancelled."
            drive = wired.application.drive
            assert drive is not None
            for _ in range(30):
                if drive.done():
                    break
                if wired.gate.waiting:
                    wired.adapter.step()
                    await wired.adapter.pace()
                    wired.gate.release()
                await asyncio.sleep(0)
            await drive
            assert started.task.status is TaskStatus.CANCELLED
            assert started.task.notice == "Task cancelled."
        finally:
            await scheduler.shutdown(1)

    with caplog.at_level("INFO", logger="robot_platform.application"):
        asyncio.run(run())
    assert backend.prompts == []
    messages = [record.getMessage() for record in caplog.records]
    assert "cancel" in messages
    assert "task terminal" in messages


def test_unlock_phrase_releases_the_latch_without_the_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Набранный unlock снимает блокировку stop. Модель эту фразу не видит."""
    backend = ScriptedBackend([json.dumps(_HOP)])
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        await stack.adapter.connect()
        await stack.application.emergency_stop()
        assert stack.safety.latched
        planner, scheduler = _planner(backend, timeout_s=5)
        wired = _with_planner(stack, planner, scheduler)
        try:
            accepted = await accept_command(
                wired,
                text="Unlock.",
                plan=None,
                request_id=None,
            )
        finally:
            await scheduler.shutdown(1)
        assert accepted.task is None
        assert accepted.response == "Lock released."
        assert stack.safety.latched is False
        assert stack.application.task is None

    with caplog.at_level("INFO", logger="robot_platform.application"):
        asyncio.run(run())
    assert backend.prompts == []
    assert any(record.getMessage() == "Lock released." for record in caplog.records)


def test_unlock_phrase_logs_nothing_when_reset_is_refused() -> None:
    """Отказ Safety не пишет уведомление и модель не вызывает."""
    backend = ScriptedBackend([json.dumps(_HOP)])
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        await stack.adapter.connect()
        stack.simulator.set_lidar_failed(True)
        stack.safety.engage("lidar")
        planner, scheduler = _planner(backend, timeout_s=5)
        wired = _with_planner(stack, planner, scheduler)
        try:
            with pytest.raises(DomainError, match="LiDAR"):
                await accept_command(
                    wired,
                    text="unlock",
                    plan=None,
                    request_id=None,
                )
        finally:
            await scheduler.shutdown(1)
        assert stack.safety.latched is True
        assert stack.application.task is None

    asyncio.run(run())
    assert backend.prompts == []


def test_cancel_phrase_without_a_task_does_not_call_the_model() -> None:
    """Без активной задачи фраза отмены модель не вызывает и запись не пишет."""
    backend = ScriptedBackend([json.dumps(_HOP)])
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        wired = _with_planner(stack, planner, scheduler)
        try:
            accepted = await accept_command(
                wired,
                text="cancel current task",
                plan=None,
                request_id=None,
            )
        finally:
            await scheduler.shutdown(1)
        assert accepted.task is None
        assert accepted.response is None
        assert stack.application.task is None

    asyncio.run(run())
    assert backend.prompts == []


def test_supplied_plan_skips_the_model() -> None:
    """Поле plan не вызывает backend и всё равно пишет фразу принятия."""
    backend = ScriptedBackend([])
    stack = build_manual_stack(ROOT, mode="manual")

    async def run() -> None:
        planner, scheduler = _planner(backend, timeout_s=5)
        wired = _with_planner(stack, planner, scheduler)
        try:
            accepted = await accept_command(
                wired,
                text="готовый план",
                plan=_HOP,
                request_id=None,
            )
            assert accepted.response == _RESPONSE[Intent.ACTION]
            assert accepted.task is not None
            drive = wired.application.drive
            assert drive is not None
            await drive
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    assert backend.prompts == []


def _planner(
    backend: TextBackend, *, timeout_s: float
) -> tuple[TextPlanner, Scheduler]:
    """Собирает планировщик на мире площадки."""
    stack = build_manual_stack(ROOT, mode="manual")
    config = SchedulerConfig(
        max_concurrent_inference=1,
        queue_size=10,
        request_timeout_s=timeout_s,
    )
    scheduler = Scheduler(config, backend)
    planner = TextPlanner(
        scheduler,
        stack.world,
        max_tokens=384,
        timeout_s=timeout_s,
    )
    return planner, scheduler


def _with_planner(
    stack: ManualStack, planner: TextPlanner, scheduler: Scheduler
) -> ManualStack:
    """Подменяет планировщик у уже собранного стека."""
    return replace(stack, planner=planner, scheduler=scheduler)
