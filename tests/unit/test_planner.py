"""Планировщик текста: ремонт по ошибке валидатора и отказ после двух попыток."""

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

    def warmup(self) -> None:
        """Прогрев не тратит заготовленные ответы."""

    def close(self) -> None:
        """Закрывать нечего."""


def test_second_prompt_carries_the_validator_error() -> None:
    """Вторая генерация — новый промпт с ошибкой, skills и отклонённым JSON."""
    bad = json.dumps(
        {
            "intent": "ACTION",
            "actions": [{"skill": "inspect_wing", "parameters": {}}],
            "clarification_question": None,
        }
    )
    backend = ScriptedBackend([bad, json.dumps(_HOP)])

    async def run() -> dict[str, object]:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            return await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)

    payload = asyncio.run(run())
    assert payload["intent"] == "ACTION"
    assert len(backend.prompts) == 2
    repair = backend.prompts[1]
    assert repair.startswith("The previous answer was rejected")
    assert "unknown skill inspect_wing" in repair
    assert "Allowed skills:" in repair
    assert "near_base" in repair
    assert "Navigate to near base and return to base." in repair
    assert "Return one JSON object" not in repair
    assert "Parameter templates:" in repair
    assert '{"area_id": "<area>"}' in repair


def test_prompts_name_parameter_placeholders_and_expected_keys() -> None:
    """Первый промпт даёт плейсхолдеры, второй — ключи отклонённого skill."""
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
            await planner.plan("Inspect the eastern wing and return to base.")
        finally:
            await scheduler.shutdown(1)

    asyncio.run(run())
    first = backend.prompts[0]
    assert '{"area_id": "<area>"}' in first
    assert '{"waypoint_id": "<waypoint>"}' in first
    assert '{"task_id": "<id>"}' in first
    assert "other skills: parameters {}" in first
    assert "intent is one of ACTION, STOP, INITIALIZE, CLARIFICATION, UNKNOWN." in first
    assert "Never add navigate_to_waypoint before or after inspect_area" in first
    assert '"area_id": "eastern_wing"' not in first
    repair = backend.prompts[1]
    assert "invalid parameters for inspect_area" in repair
    assert "Expected keys:" in repair
    assert 'inspect_area: parameters {"area_id": "<area>"}' in repair
    assert "return_to_base: parameters {}" in repair
    assert "Return one JSON object" not in repair
    assert "ACTION EXTRACTION RULES" not in repair


def test_two_failures_reject_the_plan() -> None:
    """Две неудачи не оставляют задачу."""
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
    assert len(backend.prompts) == 2


def test_unknown_intent_is_repaired_like_a_validation_error() -> None:
    """UNKNOWN отклоняется и уходит во вторую генерацию, как ошибка валидатора."""
    unknown = json.dumps(
        {"intent": "UNKNOWN", "actions": [], "clarification_question": None}
    )
    backend = ScriptedBackend([unknown, json.dumps(_HOP)])

    async def run() -> dict[str, object]:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            return await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)

    payload = asyncio.run(run())
    assert payload == _HOP
    assert len(backend.prompts) == 2
    assert "UNKNOWN cannot be interpreted" in backend.prompts[1]


def test_action_stop_robot_is_repaired_with_that_error() -> None:
    """ACTION и stop_robot отклоняются, вторая генерация получает эту ошибку."""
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

    async def run() -> dict[str, object]:
        planner, scheduler = _planner(backend, timeout_s=5)
        try:
            return await planner.plan("Stop the robot immediately.")
        finally:
            await scheduler.shutdown(1)

    payload = asyncio.run(run())
    assert payload["intent"] == "STOP"
    assert len(backend.prompts) == 2
    assert "stop_robot must be the only action in a STOP plan" in backend.prompts[1]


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
    """Два ответа UNKNOWN исчерпывают повторы и задачу не создают."""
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
    assert len(backend.prompts) == 2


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


def test_seventh_action_is_rejected_and_can_be_repaired() -> None:
    """План длиннее шести действий отклоняется и попадает в текст ремонта."""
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
            payload = await planner.plan("Navigate to near base and return to base.")
        finally:
            await scheduler.shutdown(1)
        assert payload == _HOP

    asyncio.run(run())
    assert "more than 6 actions" in backend.prompts[1]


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

        def warmup(self) -> None:
            """Прогрев не блокируется."""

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
