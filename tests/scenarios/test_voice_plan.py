"""Полный голосовой прогон на симуляторе. Гарнитура и модели не открываются.

Фраза приходит готовым текстом сегмента, план — готовым JSON.
Тики крутит сам тест, пока задача не станет терминальной.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

from robot_platform.agent.planner import TextPlanner
from robot_platform.api.drive import release_waiting_tick, start_pacing
from robot_platform.api.report import build_report
from robot_platform.composition import ManualStack, build_manual_stack
from robot_platform.domain.task import StepStatus, Task, TaskStatus
from robot_platform.inference.config import SchedulerConfig
from robot_platform.inference.scheduler import Scheduler
from robot_platform.voice.audio import Clip
from robot_platform.voice.lexicon import command_terms
from robot_platform.voice.session import VoiceSession

ROOT = Path(__file__).resolve().parents[2]
_WING = json.loads(
    (ROOT / "configs" / "plans" / "inspect_eastern_wing.json").read_text(
        encoding="utf-8"
    )
)
_RETURN = {
    "intent": "ACTION",
    "actions": [{"skill": "return_to_base", "parameters": {}}],
    "clarification_question": None,
}
_VISITS = [
    "eastern_entrance",
    "eastern_waypoint_1",
    "eastern_waypoint_2",
    "eastern_waypoint_3",
    "base",
]


class _Script:
    """Отдаёт заготовленный ответ модели и считает вызовы."""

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


class _Ear:
    """Подмена распознавания и синтеза. Устройство не открывает."""

    def __init__(self) -> None:
        """Готовит пустую фразу и список произнесённого."""
        self.phrase = ""
        self.spoken: list[str] = []

    def transcribe(self, pcm: bytes) -> str:
        """Возвращает фразу, которую тест положил вместо микрофона."""
        del pcm
        return self.phrase

    def synthesize(self, text: str) -> Clip:
        """Запоминает фразу и отдаёт её как короткий клип."""
        self.spoken.append(text)
        return Clip(text.encode(), 16000)


def test_voice_return_reaches_base_and_speaks_both_notices() -> None:
    """«return to base» доезжает до базы. Сначала принятие, затем завершение."""
    script = _Script([json.dumps(_RETURN)])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "return to base")
        task = await _finish(stack, session)
        assert task.status is TaskStatus.COMPLETED
        assert [item.waypoint_id for item in task.result.visits] == ["base"]
        assert ear.spoken == ["Task accepted.", "Task completed."]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 1


def test_voice_inspection_walks_the_eastern_wing() -> None:
    """«inspect eastern wing» обходит крыло и возвращается на базу."""
    script = _Script([json.dumps(_WING)])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "inspect eastern wing")
        task = await _finish(stack, session)
        assert task.status is TaskStatus.COMPLETED
        assert [item.waypoint_id for item in task.result.visits] == _VISITS
        report = build_report(task)
        assert report.partial is False
        assert report.error is None
        assert ear.spoken[0] == "Task accepted."
        assert ear.spoken[-1] == "Task completed."
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 1


def test_voice_stop_latches_without_the_model() -> None:
    """«stop robot» ставит блокировку и говорит немедленную остановку."""
    script = _Script([])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "stop robot")
        await _drain(session)
        assert stack.safety.latched
        assert stack.application.tasks == []
        assert ear.spoken == ["Immediate stop."]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 0


def test_voice_cancel_stops_the_running_inspection() -> None:
    """«cancel current task» посреди крыла отменяет поездку и не открывает новую."""
    script = _Script([json.dumps(_WING)])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "inspect eastern wing")
        task = await _until_entrance(stack)
        await _say(session, ear, "cancel current task")
        await _drain(session)
        assert task.status is TaskStatus.CANCELLED
        assert task.notice == "Task cancelled."
        assert stack.application.tasks == [task]
        assert ear.spoken == ["Task accepted.", "Task cancelled."]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 1


def test_voice_action_while_latched_does_not_start_a_task() -> None:
    """При стоящем latch фраза ACTION задачу не записывает и принятие не говорит."""
    script = _Script([json.dumps(_RETURN)])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "stop robot")
        await _say(session, ear, "return to base")
        await _drain(session)
        assert stack.safety.latched
        assert stack.application.tasks == []
        assert ear.spoken == ["Immediate stop."]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 1


def test_voice_unlock_releases_the_stop_latch() -> None:
    """«unlock» после stop снимает блокировку и произносит уведомление."""
    script = _Script([])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "stop robot")
        await _say(session, ear, "unlock")
        await _drain(session)
        assert stack.safety.latched is False
        assert stack.application.tasks == []
        assert ear.spoken == ["Immediate stop.", "Lock released."]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 0


def test_voice_unknown_phrase_is_spoken_and_creates_no_task() -> None:
    """Фраза вне каталога звучит отказом и задачу не создаёт."""
    script = _Script([])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "hello there")
        await _drain(session)
        assert stack.application.tasks == []
        assert ear.spoken == ["Invald command"]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 0


def test_voice_bad_plan_json_is_spoken_and_creates_no_task() -> None:
    """Неразборный JSON плана звучит отказом и задачу не создаёт."""
    script = _Script(["не json"])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "return to base")
        await _drain(session)
        assert stack.application.tasks == []
        assert ear.spoken == ["Ivalid command json object"]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 1


def test_voice_lidar_failure_speaks_and_keeps_a_partial_report() -> None:
    """Отказ лидара после входа говорит обе фразы и оставляет частичный отчёт."""
    script = _Script([json.dumps(_WING)])
    stack, session, ear = _stage(script)

    async def run() -> None:
        await _boot(stack, session)
        await _say(session, ear, "inspect eastern wing")
        task = await _finish(stack, session, fail_after_entrance=True)
        assert task.status is TaskStatus.FAILED
        assert task.error == "LIDAR_FAILED"
        assert [item.waypoint_id for item in task.result.visits] == ["eastern_entrance"]
        assert task.steps[0].status is StepStatus.FAILED
        assert task.steps[1].status is StepStatus.SKIPPED
        report = build_report(task)
        assert report.partial is True
        assert report.error == "LIDAR_FAILED"
        assert stack.safety.latched
        assert ear.spoken == [
            "Task accepted.",
            "Lidar failed.",
            "Task failed. LIDAR_FAILED",
        ]
        await _shutdown(stack)

    asyncio.run(run())
    assert script.calls == 1


def _stage(script: _Script) -> tuple[ManualStack, VoiceSession, _Ear]:
    """Собирает ручной стек, подставную модель и голос без устройства."""
    stack = build_manual_stack(ROOT, mode="manual")
    stack.gate.arm()
    scheduler = Scheduler(
        SchedulerConfig(
            max_concurrent_inference=1,
            queue_size=10,
            request_timeout_s=30,
        ),
        script,
    )
    planner = TextPlanner(scheduler, stack.world, max_tokens=384, timeout_s=30)
    stack = replace(stack, planner=planner, scheduler=scheduler)
    ear = _Ear()

    def play(
        clip: Clip,
        epoch: int,
        current: object,
        abort: object,
    ) -> None:
        """Проигрывание без устройства. Клип уже записан синтезом."""
        del clip, epoch, current, abort

    session = VoiceSession(
        stack.application,
        scheduler,
        planner,
        ear.transcribe,
        ear.synthesize,
        play=play,
        before_motion=lambda: start_pacing(stack),
        release_tick=lambda: release_waiting_tick(stack),
        terms=command_terms(stack.world),
    )
    session.enabled = True
    return stack, session, ear


async def _boot(stack: ManualStack, session: VoiceSession) -> None:
    """Подключает робота и направляет уведомления задачи в голос."""
    await stack.adapter.connect()
    assert stack.scheduler is not None
    stack.scheduler.start()
    session._event_loop = asyncio.get_running_loop()
    stack.application._announce = session._schedule_notice


async def _say(session: VoiceSession, ear: _Ear, phrase: str) -> None:
    """Кладёт фразу в ухо и проводит один сегмент."""
    ear.phrase = phrase
    session._segment += 1
    await session._on_segment(b"pcm", session._segment)


async def _finish(
    stack: ManualStack,
    session: VoiceSession,
    *,
    fail_after_entrance: bool = False,
) -> Task:
    """Крутит тики до конца поездки и даёт очередям фраз договорить."""
    drive = stack.application.drive
    assert drive is not None
    for _ in range(20000):
        if drive.done():
            break
        if fail_after_entrance and _entered(stack) and not stack.simulator.lidar_failed:
            stack.simulator.set_lidar_failed(True)
        if stack.gate.waiting:
            await release_waiting_tick(stack)
        else:
            await asyncio.sleep(0)
    else:
        raise AssertionError("поездка не завершилась")
    task = await drive
    assert task is not None
    await _drain(session)
    return task


async def _until_entrance(stack: ManualStack) -> Task:
    """Крутит тики, пока восточный вход не записан и поездка ещё идёт."""
    drive = stack.application.drive
    assert drive is not None
    for _ in range(20000):
        task = stack.application.task
        if task is not None and task.status is TaskStatus.RUNNING and _entered(stack):
            return task
        if drive.done():
            raise AssertionError("поездка кончилась до входа")
        if stack.gate.waiting:
            await release_waiting_tick(stack)
        else:
            await asyncio.sleep(0)
    raise AssertionError("вход не достигнут")


def _entered(stack: ManualStack) -> bool:
    """Истина, когда посещение восточного входа уже лежит в задаче."""
    task = stack.application.task
    if task is None:
        return False
    return any(item.waypoint_id == "eastern_entrance" for item in task.result.visits)


async def _drain(session: VoiceSession) -> None:
    """Даёт очередям синтеза и уведомлений опустеть.

    Несколько пустых ходов подряд нужны, чтобы отложенный announce успел
    поставить фразу и синтез её договорил.
    """
    idle = 0
    for _ in range(500):
        if idle >= 5:
            return
        await asyncio.sleep(0)
        busy = (
            bool(session._notices) or session._producer is not None or session._playing
        )
        idle = 0 if busy else idle + 1


async def _shutdown(stack: ManualStack) -> None:
    """Останавливает слот модели."""
    assert stack.scheduler is not None
    await stack.scheduler.shutdown(1)
