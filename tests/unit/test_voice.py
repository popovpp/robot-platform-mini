"""Голос без моделей и без гарнитуры: нарезка, команды, кеш и очередь."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from robot_platform.application.fixed_plan import (
    _log_terminal,
    parse_fixed_plan,
    terminal_notice,
)
from robot_platform.application.platform import _accepted, spoken_for
from robot_platform.domain.errors import DomainError, PlanRejected
from robot_platform.domain.robot import StopResult
from robot_platform.domain.task import StepRecord, Task, TaskSource, TaskStatus
from robot_platform.domain.world import Waypoint, World
from robot_platform.inference.config import SchedulerConfig
from robot_platform.inference.scheduler import (
    PRIORITY_DIAGNOSTICS,
    PRIORITY_LLM,
    Scheduler,
)
from robot_platform.voice.audio import Clip, probe_device, resample
from robot_platform.voice.config import load_voice_config
from robot_platform.voice.lexicon import (
    command_terms,
    initial_prompt,
    mentions_command,
    tokens,
)
from robot_platform.voice.route import command_kind
from robot_platform.voice.segmenter import Segmenter
from robot_platform.voice.session import VoiceSession, startup_line

_TERMS = frozenset(
    tokens(
        "inspect_area eastern_wing return_to_base navigate_to_waypoint "
        "base near_base warm_up eastern_waypoint_2 stop_robot"
    )
)

ROOT = Path(__file__).resolve().parents[2]
_ACTION = {
    "intent": "ACTION",
    "actions": [{"skill": "warm_up", "parameters": {}}],
    "clarification_question": None,
}
_QUESTION = {
    "intent": "CLARIFICATION",
    "actions": [],
    "clarification_question": "Which wing?",
}


class _Idle:
    """Backend очереди. Голосовые тесты вызывают run, а не complete."""

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Не используется."""
        del prompt, max_tokens
        return ""

    def close(self) -> None:
        """Выгружать нечего."""


class _App:
    """Приложение, которое только считает остановки и принятые планы."""

    def __init__(self) -> None:
        """Готовит пустые списки."""
        self.stops = 0
        self.plans: list[tuple[object, TaskSource]] = []

    async def emergency_stop(self) -> None:
        """Считает стоп, не трогая симулятор."""
        self.stops += 1

    async def open_command(
        self,
        plan: dict[str, Any],
        *,
        description: str,
        source: TaskSource,
        before_motion: Callable[[], None] | None = None,
    ) -> object:
        """Принимает план так же, как Application, но без движения."""
        del description
        self.plans.append((plan, source))
        if before_motion is not None and plan.get("intent") == "ACTION":
            before_motion()
        return _accepted(parse_fixed_plan(plan))


class _Busy(_App):
    """Занятое движение: отмена сразу делает задачу терминальной."""

    def __init__(self, task: Task) -> None:
        """Запоминает живую задачу."""
        super().__init__()
        self.task = task
        self.cancels = 0

    async def cancel_current_task(self) -> Task:
        """Считает отмену и закрывает задачу без latch."""
        self.cancels += 1
        self.task.mark(TaskStatus.CANCELLED, now=datetime.now(UTC))
        return self.task


class _Reject:
    """Планировщик, который не принимает фразу."""

    def __init__(self) -> None:
        """Готовит список увиденных фраз."""
        self.texts: list[str] = []

    async def plan(self, text: str) -> dict[str, Any]:
        """Поднимает отказ проверки. Задачу не создаёт."""
        self.texts.append(text)
        raise RuntimeError("план отклонён")


class _Planner:
    """Возвращает один план. Может подождать, чтобы ход успел устареть."""

    def __init__(
        self,
        plan: dict[str, Any],
        gate: asyncio.Event | None = None,
        entered: asyncio.Event | None = None,
    ) -> None:
        """Запоминает план и защёлку."""
        self.payload = plan
        self.gate = gate
        self.entered = entered
        self.texts: list[str] = []

    async def plan(self, text: str) -> dict[str, Any]:
        """Отдаёт план после защёлки, если она есть."""
        self.texts.append(text)
        if self.entered is not None:
            self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        return self.payload


def _session(
    planner: Any,
    synthesize: Callable[[str], Clip],
    transcribe: Callable[[bytes], str],
    played: list[bytes],
    before_motion: Callable[[], None] | None = None,
) -> tuple[VoiceSession, Scheduler]:
    """Собирает сессию с подменённым плеером и уже открытым слотом."""
    scheduler = Scheduler(
        SchedulerConfig(max_concurrent_inference=1, queue_size=4, request_timeout_s=5),
        _Idle(),
    )

    def play(
        clip: Clip,
        epoch: int,
        current: Callable[[], int],
        abort: threading.Event,
    ) -> None:
        """Запоминает PCM, устройство не открывает."""
        del epoch, current, abort
        played.append(clip.pcm)

    session = VoiceSession(
        _App(),
        scheduler,
        planner,
        transcribe,
        synthesize,
        play=play,
        before_motion=before_motion,
        terms=_TERMS,
    )
    session.enabled = True
    return session, scheduler


def _world_with(*points: tuple[str, str]) -> World:
    """Мир из переданных точек. Номера в именах задают словарные числительные."""
    waypoints = [
        Waypoint(waypoint_id=waypoint_id, name=name, x=1, y=1)
        for waypoint_id, name in points
    ]
    return World(
        world_id="yard",
        name="Yard",
        width_m=10,
        height_m=10,
        base_waypoint_id=waypoints[0].waypoint_id,
        obstacles=[],
        restricted_zones=[],
        waypoints=waypoints,
        areas=[],
    )


def _cutter() -> Segmenter:
    """Короткий нарезчик: два кадра речи уже достаточно, два тихих закрывают фразу."""
    return Segmenter(
        frame_ms=20, pre_roll_ms=40, silence_ms=40, min_speech_ms=40, max_segment_s=1
    )


def test_segment_drops_short_and_damaged_audio() -> None:
    """Короткая и порванная фразы не уходят в распознавание."""
    short = _cutter()
    assert short.push(b"a", speech=True).started is True
    assert short.push(b"b", speech=False).pcm is None
    dropped = short.push(b"c", speech=False)
    assert dropped.drop is True

    broken = _cutter()
    broken.push(b"p", speech=True)
    broken.push(b"q", speech=True)
    broken.mark_damaged()
    broken.push(b"r", speech=False)
    assert broken.push(b"s", speech=False).drop is True


def test_segment_returns_a_whole_phrase() -> None:
    """Достаточная речь вместе с хвостовой тишиной возвращается одним куском."""
    cutter = _cutter()
    cutter.push(b"0", speech=False)
    assert cutter.push(b"1", speech=True).started is True
    cutter.push(b"2", speech=True)
    cutter.push(b"3", speech=False)
    ready = cutter.push(b"4", speech=False)
    assert ready.drop is False
    assert ready.pcm == b"01234"


def test_voice_yaml_matches_the_audio_track() -> None:
    """Рабочий voice.yaml хранит кадр 20 мс и паузы среза."""
    config = load_voice_config(ROOT / "configs" / "voice.yaml")
    assert config.frame_ms == 20
    assert config.pre_roll_ms == 300
    assert config.silence_ms == 800
    assert config.min_speech_ms == 450
    assert config.max_segment_s == 20
    assert config.playback_limit_s == 30
    assert config.vad_mode == 3
    assert config.capture_rate == 16000
    assert config.playback_rate == 22050


def test_new_default_device_reopens_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Смена системного устройства закрывает старый вход и открывает новый."""

    class Stream:
        """Запоминает, что поток закрыли."""

        def __init__(self) -> None:
            """Ещё не закрыт."""
            self.stopped = False

        def stop(self) -> None:
            """Отмечает остановку."""
            self.stopped = True

        def close(self) -> None:
            """Отмечает закрытие."""
            self.stopped = True

    async def run() -> None:
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: Clip(text.encode(), 16000),
            lambda pcm: "",
            [],
        )
        old = Stream()
        session._stream = old
        session._devices = (1, 2)
        session._segmenter.push(b"x", speech=True)
        opened: list[object] = []

        def start(ring: object) -> Stream:
            """Запоминает кольцо и отдаёт новый поток."""
            opened.append(ring)
            return Stream()

        monkeypatch.setattr(
            "robot_platform.voice.session.active_devices", lambda: (9, 2)
        )
        monkeypatch.setattr("robot_platform.voice.session.probe_device", lambda: True)
        monkeypatch.setattr("robot_platform.voice.session.start_capture", start)
        await session._follow_device()
        await scheduler.shutdown(1)
        assert old.stopped is True
        assert session._devices == (9, 2)
        assert opened
        assert session._segmenter.push(b"a", speech=True).started is True

    asyncio.run(run())


def test_command_kind_ignores_case_and_punctuation() -> None:
    """Стоп, повтор и отмена узнаются без учёта регистра и пунктуации."""
    assert command_kind("STop robot") == "stop"
    assert command_kind("stop robot.") == "stop"
    assert command_kind("Repead") == "plan"
    assert command_kind("repeat!") == "repeat"
    assert command_kind("Cancel, current task.") == "cancel"
    assert command_kind("CANCEL current task") == "cancel"
    assert command_kind("cancel the task") == "plan"
    assert command_kind("Unlock.") == "unlock"
    assert command_kind("go to the dock") == "plan"


def test_phrase_must_share_a_word_with_the_catalog() -> None:
    """Лишнее слово бракует фразу. Слово числа берётся из номера точки."""
    site = World.model_validate(
        json.loads((ROOT / "configs" / "worlds" / "construction_site.json").read_text())
    )
    terms = command_terms(site)
    assert mentions_command("You", terms) is False
    assert mentions_command("return to base", terms) is True
    assert mentions_command("waypoint two", terms) is True
    assert mentions_command("inspect the eastern wing", terms) is True
    assert (
        mentions_command("inspect the eastern wing and return to base", terms) is True
    )
    assert mentions_command("go to eastern entrance", terms) is True
    assert mentions_command("repeat", terms) is True
    assert mentions_command("cancel task", terms) is True
    assert mentions_command("navigate to nearby space", terms) is False
    shelf = _world_with(("base", "Base"), ("shelf_9", "Shelf 9"))
    shelf_terms = command_terms(shelf)
    assert mentions_command("nine", shelf_terms) is True
    assert mentions_command("two", shelf_terms) is False


def test_initial_prompt_lists_the_command_catalog() -> None:
    """Подсказка Whisper собирается словарём и примерами команд этого мира."""
    site = World.model_validate(
        json.loads((ROOT / "configs" / "worlds" / "construction_site.json").read_text())
    )
    prompt = initial_prompt(site)
    for phrase in (
        "navigate to eastern entrance",
        "navigate to eastern waypoint two",
        "go to eastern entrance",
        "go to eastern waypoint two",
        "inspect eastern wing",
        "stop robot",
        "cancel current task",
        "repeat",
        "get robot state",
        "return to base",
        "warm up",
    ):
        assert phrase in prompt
    for phrase in (
        "stop the robot",
        "repeat the command",
        "check",
        "go to the area near base",
        "north",
        "western",
        "lidar",
    ):
        assert phrase not in prompt


def test_phrase_reaches_the_planner_without_commas() -> None:
    """В модель уходит фраза без запятых и точек, в нижнем регистре."""

    async def run() -> None:
        planner = _Planner(_ACTION)
        session, scheduler = _session(
            planner,
            lambda text: _clip(text, []),
            lambda pcm: "Return, to base.",
            [],
        )
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert planner.texts == ["return to base"]

    asyncio.run(run())


def test_rejected_plan_is_spoken_when_it_appears(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Неудачный JSON плана сразу произносится и пишется в журнал."""

    class _Rejects(_Planner):
        """Подменяет план отказом проверяющего."""

        async def plan(self, text: str) -> dict[str, Any]:
            """Запоминает фразу и отклоняет её."""
            self.texts.append(text)
            raise PlanRejected("План не прошёл проверку.")

    async def run() -> None:
        spoken: list[str] = []
        planner = _Rejects(_ACTION)
        session, scheduler = _session(
            planner,
            lambda text: _clip(text, spoken),
            lambda pcm: "return to base",
            [],
        )
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert planner.texts == ["return to base"]
        assert spoken == ["Ivalid command json object"]
        assert session.application.plans == []

    with caplog.at_level(logging.INFO, logger="robot_platform.voice"):
        asyncio.run(run())
    assert any(
        getattr(record, "fields", {}).get("phrase") == "return to base"
        and getattr(record, "fields", {}).get("error") == "План не прошёл проверку."
        for record in caplog.records
    )


def test_resample_changes_length() -> None:
    """Удвоение частоты удваивает число отсчётов."""
    pcm = b"\x00\x10" * 8
    assert len(resample(pcm, 16000, 32000)) == 32


def test_probe_failure_reports_text_mode(caplog: pytest.LogCaptureFixture) -> None:
    """Сломанное устройство не включает голос и пишет строку в журнал."""

    def broken() -> str:
        """Изображает отказ открытия потока."""
        raise OSError("нет устройства")

    with caplog.at_level(logging.ERROR, logger="robot_platform.voice"):
        assert probe_device(broken) is False
    assert any(
        "работает в режиме text" in record.message and "OSError" in record.message
        for record in caplog.records
    )


def test_startup_line_follows_initialize() -> None:
    """Фразу прогрева даёт только принятый INITIALIZE."""
    assert startup_line(None) is None
    assert startup_line({"intent": "ACTION"}) is None
    assert startup_line({"intent": "INITIALIZE"}) == "Warming up the model."


def test_spoken_clarification_is_the_question() -> None:
    """В динамик уходит вопрос, в поле response остаётся короткая метка."""
    accepted = _accepted(parse_fixed_plan(_QUESTION))
    assert accepted.response == "Clarifying question."
    assert spoken_for(accepted) == "Which wing?"


def test_terminal_phrases() -> None:
    """Завершение, отказ и отмена получают свои фразы, включая код ошибки."""
    assert terminal_notice(TaskStatus.COMPLETED, None) == "Task completed."
    assert terminal_notice(TaskStatus.CANCELLED, None) == "Task cancelled."
    assert (
        terminal_notice(TaskStatus.FAILED, "LIDAR_FAILED")
        == "Task failed. LIDAR_FAILED"
    )
    task = Task(
        description="ход",
        created_at=datetime.now(UTC),
        status=TaskStatus.COMPLETED,
        steps=[StepRecord(skill="warm_up")],
    )
    heard: list[str] = []

    class Host:
        """Запоминает фразу, которую платформа отдаёт голосу."""

        async def emergency_stop(self) -> StopResult:
            """В этом тесте остановка не вызывается."""
            return StopResult(
                stop_requested=True,
                stop_confirmed=True,
                emergency_latched=True,
                simulation_timestamp=0,
            )

        def announce(self, text: str) -> None:
            """Кладёт фразу в список теста."""
            heard.append(text)

    assert _log_terminal(task, Host()).notice == "Task completed."
    assert heard == ["Task completed."]


def test_cancel_phrase_stops_the_trip_without_the_planner() -> None:
    """«cancel current task» отменяет поездку, произносит уведомление и в модель не идёт."""

    async def run() -> None:
        spoken: list[str] = []
        planner = _Planner(_ACTION)
        session, scheduler = _session(
            planner,
            lambda text: _clip(text, spoken),
            lambda pcm: "Cancel, current task.",
            [],
        )
        now = datetime.now(UTC)
        task = Task(
            description="inspect",
            created_at=now,
            steps=[StepRecord(skill="inspect_area")],
        )
        task.mark(TaskStatus.RUNNING, now=now)

        class _Noted(_Busy):
            """Закрывает поездку и отдаёт ту же фразу, что пишет завершение задачи."""

            async def cancel_current_task(self) -> Task:
                """Ставит отмену и уведомление «Task cancelled.»."""
                closed = await super().cancel_current_task()
                closed.notice = "Task cancelled."
                session._schedule_notice(closed.notice)
                return closed

        session.application = _Noted(task)
        session._event_loop = asyncio.get_running_loop()
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert planner.texts == []
        assert task.status is TaskStatus.CANCELLED
        assert spoken == ["Task cancelled."]
        assert session.application.plans == []
        assert session.application.stops == 0

    asyncio.run(run())


def test_cancel_without_a_task_skips_the_planner() -> None:
    """Без живой задачи фраза отмены молчит и в модель не идёт."""

    async def run() -> None:
        spoken: list[str] = []
        planner = _Planner(_ACTION)
        session, scheduler = _session(
            planner,
            lambda text: _clip(text, spoken),
            lambda pcm: "cancel current task",
            [],
        )
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert planner.texts == []
        assert spoken == []
        assert session.application.plans == []

    asyncio.run(run())


def test_unlock_releases_the_latch_and_speaks_without_a_plan() -> None:
    """«unlock» снимает блокировку, произносит уведомление и в модель не идёт."""

    async def run() -> None:
        spoken: list[str] = []
        planner = _Planner(_ACTION)

        class _Latch(_App):
            """Считает снятие блокировки и отдаёт фразу уведомления."""

            def __init__(self) -> None:
                """Готовит счётчик."""
                super().__init__()
                self.unlocked = 0

            def unlock(self) -> str:
                """Возвращает ту же фразу, что пишет Application."""
                self.unlocked += 1
                return "Lock released."

        session, scheduler = _session(
            planner,
            lambda text: _clip(text, spoken),
            lambda pcm: "Unlock.",
            [],
        )
        session.application = _Latch()
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert planner.texts == []
        assert session.application.unlocked == 1
        assert spoken == ["Lock released."]
        assert session.application.plans == []

    asyncio.run(run())


def test_unlock_stays_silent_when_the_latch_stays() -> None:
    """Отказ снятия блокировки уведомление не создаёт и в модель не идёт."""

    async def run() -> None:
        spoken: list[str] = []
        planner = _Planner(_ACTION)

        class _Held(_App):
            """Блокировка остаётся."""

            def unlock(self) -> str:
                """Повторяет отказ Safety."""
                raise DomainError("скорость не нулевая")

        session, scheduler = _session(
            planner,
            lambda text: _clip(text, spoken),
            lambda pcm: "unlock",
            [],
        )
        session.application = _Held()
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert planner.texts == []
        assert spoken == []

    asyncio.run(run())


def test_stop_bypasses_the_planner_and_speaks_after() -> None:
    """«stop robot» сразу останавливает и только потом говорит фразу."""

    async def run() -> None:
        played: list[bytes] = []
        spoken: list[str] = []
        planner = _Planner(_ACTION)
        session, scheduler = _session(
            planner,
            lambda text: _clip(text, spoken),
            lambda pcm: "Stop robot.",
            played,
        )
        scheduler.start()
        await session._on_segment(b"pcm", session.epoch)
        await scheduler.shutdown(1)
        app = session.application
        assert app.stops == 1
        assert planner.texts == []
        assert spoken == ["Immediate stop."]

    asyncio.run(run())


def test_repeat_replays_cache_without_a_second_synthesis() -> None:
    """Повтор играет первый PCM и Piper больше не вызывает."""

    async def run() -> None:
        played: list[bytes] = []
        spoken: list[str] = []
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: _clip(text, spoken),
            lambda pcm: "repeat",
            played,
        )
        scheduler.start()
        await session.speak("Task accepted.")
        await session._on_segment(b"pcm", session.epoch)
        await scheduler.shutdown(1)
        assert spoken == ["Task accepted."]
        assert played == [b"Task accepted.", b"Task accepted."]

    asyncio.run(run())


def test_repeat_stays_silent_until_the_clip_exists() -> None:
    """Нет готового клипа или синтез ещё идёт — повтор ничего не играет."""

    async def run() -> None:
        played: list[bytes] = []
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: Clip(text.encode(), 16000),
            lambda pcm: "repeat",
            played,
        )
        scheduler.start()
        await session._play_cached(session.epoch)
        session._producer = object()
        session.cache = Clip(b"cached", 16000)
        await session._play_cached(session.epoch)
        session._producer = None
        await session._play_cached(session.epoch)
        await scheduler.shutdown(1)
        assert played == [b"cached"]

    asyncio.run(run())


def test_next_clip_opens_after_the_previous_one_closes() -> None:
    """Второй клип открывает поток после закрытия первого, в том числе после обрыва."""

    async def run() -> None:
        order: list[str] = []
        opened = threading.Event()

        def play(
            clip: Clip,
            epoch: int,
            current: Callable[[], int],
            abort: threading.Event,
        ) -> None:
            """Держит первый клип, пока ход не сменится, и пишет порядок."""
            name = clip.pcm.decode()
            order.append(f"open {name}")
            if name == "one":
                opened.set()
                while current() == epoch and not abort.is_set():
                    abort.wait(0.01)
            order.append(f"close {name}")

        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: Clip(text.encode(), 16000),
            lambda pcm: "",
            [],
        )
        session._play_clip = play
        scheduler.start()
        first = asyncio.create_task(session._play(Clip(b"one", 16000), session.epoch))
        await asyncio.to_thread(opened.wait, 2)
        session._cut_playback()
        await session._play(Clip(b"two", 16000), session.epoch)
        await first
        await scheduler.shutdown(1)
        assert order == ["open one", "close one", "open two", "close two"]

    asyncio.run(run())


def test_stale_turn_does_not_open_a_command() -> None:
    """План, опоздавший после уже открытой более новой команды, задачу не создаёт."""

    async def run() -> None:
        played: list[bytes] = []
        gate = asyncio.Event()
        entered = asyncio.Event()
        session, scheduler = _session(
            _Planner(_ACTION, gate, entered),
            lambda text: _clip(text, []),
            lambda pcm: "return to base",
            played,
        )
        scheduler.start()
        job = asyncio.create_task(session._on_segment(b"pcm", 0))
        await entered.wait()
        session._course = 2
        gate.set()
        await job
        await scheduler.shutdown(1)
        assert session.application.plans == []

    asyncio.run(run())


def test_new_sound_does_not_drop_the_plan() -> None:
    """Шорох во время генерации не мешает открыть уже распознанную команду."""

    async def run() -> None:
        gate = asyncio.Event()
        entered = asyncio.Event()
        session, scheduler = _session(
            _Planner(_ACTION, gate, entered),
            lambda text: _clip(text, []),
            lambda pcm: "inspect eastern wing",
            [],
        )
        scheduler.start()
        job = asyncio.create_task(session._on_segment(b"pcm", 1))
        await entered.wait()
        session._segment = 2
        gate.set()
        await job
        await scheduler.shutdown(1)
        assert len(session.application.plans) == 1

    asyncio.run(run())


def test_closed_segment_replaces_waiting_recognition_only() -> None:
    """Новый сегмент снимает ждущее распознавание и оставляет заявку плана."""

    async def run() -> None:
        gate = threading.Event()
        entered = threading.Event()
        planner = _Planner(_ACTION)

        def transcribe(pcm: bytes) -> str:
            """Новая фраза идёт в план, старая до модели не доходит."""
            return "return to base" if pcm == b"new" else "inspect eastern wing"

        session, scheduler = _session(
            planner,
            lambda text: _clip(text, []),
            transcribe,
            [],
        )

        def occupy() -> str:
            """Держит слот, пока оба ожидания не встанут в очередь."""
            entered.set()
            assert gate.wait(2)
            return "held"

        scheduler.start()
        deadline = asyncio.get_running_loop().time() + 5
        holder = asyncio.create_task(
            scheduler.run(occupy, priority=PRIORITY_DIAGNOSTICS, deadline=deadline)
        )
        await asyncio.to_thread(entered.wait, 2)
        plan_job = asyncio.create_task(
            scheduler.submit(
                "old plan",
                max_tokens=8,
                priority=PRIORITY_LLM,
                deadline=deadline,
            )
        )
        first = asyncio.create_task(session._on_segment(b"old", 1))
        for _ in range(50):
            if scheduler.inference_queue_length == 2:
                break
            await asyncio.sleep(0.01)
        assert scheduler.inference_queue_length == 2
        session._segment = 2
        second = asyncio.create_task(session._on_segment(b"new", 2))
        with pytest.raises(asyncio.CancelledError):
            await first
        assert scheduler.inference_queue_length == 2
        gate.set()
        assert await holder == "held"
        with suppress(asyncio.CancelledError):
            await plan_job
        await second
        await scheduler.shutdown(1)
        assert planner.texts == ["return to base"]
        assert len(session.application.plans) == 1

    asyncio.run(run())


def test_newer_plan_cancels_the_running_task() -> None:
    """Годный план новее принятого отменяет текущую задачу без latch и открывает новую."""

    async def run() -> None:
        now = datetime.now(UTC)
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: _clip(text, []),
            lambda pcm: "return to base",
            [],
        )
        task = Task(
            description="inspect",
            created_at=now,
            steps=[StepRecord(skill="inspect_area")],
        )
        task.mark(TaskStatus.RUNNING, now=now)
        busy = _Busy(task)
        session.application = busy
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert busy.cancels == 1
        assert task.status is TaskStatus.CANCELLED
        assert busy.stops == 0
        assert len(busy.plans) == 1

    asyncio.run(run())


def test_noise_does_not_cancel_the_running_task(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Лишнее слово не снимает план и сразу произносит отказ."""

    async def run() -> None:
        now = datetime.now(UTC)
        spoken: list[str] = []
        planner = _Planner(_ACTION)
        session, scheduler = _session(
            planner,
            lambda text: _clip(text, spoken),
            lambda pcm: "you",
            [],
        )
        task = Task(
            description="inspect",
            created_at=now,
            steps=[StepRecord(skill="inspect_area")],
        )
        task.mark(TaskStatus.RUNNING, now=now)
        busy = _Busy(task)
        session.application = busy
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert planner.texts == []
        assert busy.cancels == 0
        assert task.status is TaskStatus.RUNNING
        assert spoken == ["Invald command"]

    with caplog.at_level(logging.INFO, logger="robot_platform.voice"):
        asyncio.run(run())
    assert any(
        getattr(record, "fields", {}).get("phrase") == "you"
        for record in caplog.records
    )


def test_rejected_plan_still_cancels_the_trip() -> None:
    """Проверенная фраза отменяет поездку, даже если модель план отвергла."""

    async def run() -> None:
        now = datetime.now(UTC)
        session, scheduler = _session(
            _Reject(),
            lambda text: _clip(text, []),
            lambda pcm: "return to base",
            [],
        )
        task = Task(
            description="inspect",
            created_at=now,
            steps=[StepRecord(skill="inspect_area")],
        )
        task.mark(TaskStatus.RUNNING, now=now)
        busy = _Busy(task)
        session.application = busy
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert busy.cancels == 1
        assert task.status is TaskStatus.CANCELLED
        assert busy.plans == []

    asyncio.run(run())


@pytest.mark.parametrize("heard", ["", " \n\t "])
def test_blank_recognition_skips_the_planner(heard: str) -> None:
    """Пустой текст и одни пробелы после распознавания не идут в модель."""

    async def run() -> None:
        planner = _Planner(_ACTION)
        played: list[bytes] = []
        session, scheduler = _session(
            planner,
            lambda text: _clip(text, []),
            lambda pcm: heard,
            played,
        )
        scheduler.start()
        await session._on_segment(b"pcm", session.epoch)
        await scheduler.shutdown(1)
        assert planner.texts == []
        assert session.application.plans == []
        assert played == []

    asyncio.run(run())


def test_action_command_starts_motion() -> None:
    """Голосовой ACTION включает часы до выдачи права движения, как текстовый."""

    async def run() -> None:
        started: list[str] = []
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: _clip(text, []),
            lambda pcm: "return to base",
            [],
            before_motion=lambda: started.append("go"),
        )
        scheduler.start()
        await session._on_segment(b"pcm", session.epoch)
        await scheduler.shutdown(1)
        assert started == ["go"]
        assert session.application.plans

    asyncio.run(run())


def test_clarification_caches_the_question() -> None:
    """В кеше лежит произнесённый вопрос, а не метка Clarifying question."""

    async def run() -> None:
        played: list[bytes] = []
        spoken: list[str] = []
        session, scheduler = _session(
            _Planner(_QUESTION),
            lambda text: _clip(text, spoken),
            lambda pcm: "inspect eastern wing",
            played,
        )
        scheduler.start()
        await session._on_segment(b"pcm", session.epoch)
        await scheduler.shutdown(1)
        assert spoken == ["Which wing?"]
        assert session.cache is not None
        assert session.cache.pcm == b"Which wing?"

    asyncio.run(run())


def test_older_clip_does_not_replace_the_cache() -> None:
    """Клип более раннего хода не затирает уже готовый новый."""

    async def run() -> None:
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: Clip(text.encode(), 16000),
            lambda pcm: "",
            [],
        )
        scheduler.start()
        await session._speak("new", 2, store=True)
        await session._speak("old", 1, store=True)
        await scheduler.shutdown(1)
        assert session.cache is not None
        assert session.cache.pcm == b"new"

    asyncio.run(run())


def test_cancellation_is_spoken_before_the_new_plan() -> None:
    """Отмена поездки звучит до генерации, принятие новой задачи — после неё."""

    async def run() -> None:
        spoken: list[str] = []
        at_plan: list[str] = []

        class _Order:
            """Запоминает уже сказанное к моменту запроса плана."""

            async def plan(self, text: str) -> dict[str, Any]:
                """Отдаёт ACTION и фиксирует фразы, прозвучавшие до модели."""
                del text
                at_plan.extend(spoken)
                return _ACTION

        session, scheduler = _session(
            _Order(),
            lambda text: _clip(text, spoken),
            lambda pcm: "return to base",
            [],
        )
        now = datetime.now(UTC)
        task = Task(
            description="inspect",
            created_at=now,
            steps=[StepRecord(skill="inspect_area")],
        )
        task.mark(TaskStatus.RUNNING, now=now)

        class _Told(_Busy):
            """Закрывает задачу и сразу отдаёт фразу отмены в голос."""

            async def cancel_current_task(self) -> Task:
                """Ставит отмену и то же уведомление, что пишет завершение задачи."""
                closed = await super().cancel_current_task()
                closed.notice = "Task cancelled."
                session._schedule_notice(closed.notice)
                return closed

        session.application = _Told(task)
        session._event_loop = asyncio.get_running_loop()
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert at_plan == ["Task cancelled."]
        assert spoken == ["Task cancelled.", "Task accepted."]
        assert not session._notices

    asyncio.run(run())


def test_late_cancel_notice_is_not_spoken_twice() -> None:
    """Поздний announce уже сказанной отмены второй раз её не произносит."""

    async def run() -> None:
        spoken: list[str] = []
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: _clip(text, spoken),
            lambda pcm: "return to base",
            [],
        )
        now = datetime.now(UTC)
        task = Task(
            description="inspect",
            created_at=now,
            steps=[StepRecord(skill="inspect_area")],
        )
        task.mark(TaskStatus.RUNNING, now=now)

        class _Noted(_Busy):
            """Пишет фразу в задачу, не вызывая announce."""

            async def cancel_current_task(self) -> Task:
                """Закрывает поездку и оставляет текст отмены на задаче."""
                closed = await super().cancel_current_task()
                closed.notice = "Task cancelled."
                return closed

        session.application = _Noted(task)
        scheduler.start()
        await session._on_segment(b"pcm", 1)
        await session._enqueue("Task cancelled.")
        await session._enqueue("Task cancelled.")
        await scheduler.shutdown(1)
        assert spoken == ["Task cancelled.", "Task accepted.", "Task cancelled."]

    asyncio.run(run())


def test_queued_notices_are_spoken_in_order() -> None:
    """Две фразы, пришедшие пачкой, звучат обе и в том же порядке."""

    async def run() -> None:
        spoken: list[str] = []
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: _clip(text, spoken),
            lambda pcm: "",
            [],
        )
        scheduler.start()
        session._command = session.epoch
        await session._enqueue("Lidar failed.")
        await session._enqueue("Task failed. LIDAR_FAILED")
        assert spoken == []
        session._command = None
        await session._flush()
        await scheduler.shutdown(1)
        assert spoken == ["Lidar failed.", "Task failed. LIDAR_FAILED"]
        assert not session._notices

    asyncio.run(run())


def test_planner_failure_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """Срыв плана пишется в журнал и не открывает задачу."""

    async def run() -> None:
        session, scheduler = _session(
            _Reject(),
            lambda text: _clip(text, []),
            lambda pcm: "return to base",
            [],
        )
        scheduler.start()
        with caplog.at_level("INFO", logger="robot_platform.voice"):
            await session._on_segment(b"pcm", 1)
        await scheduler.shutdown(1)
        assert session.application.plans == []

    asyncio.run(run())
    assert any(
        record.getMessage() == "ход прерван"
        and getattr(record, "fields", {}).get("error") == "RuntimeError"
        for record in caplog.records
    )


def test_notice_waits_for_the_open_command() -> None:
    """Уведомление задачи звучит после реплики текущего хода."""

    async def run() -> None:
        spoken: list[str] = []
        session, scheduler = _session(
            _Planner(_ACTION),
            lambda text: _clip(text, spoken),
            lambda pcm: "",
            [],
        )
        scheduler.start()
        session._command = session.epoch
        await session._enqueue("Task completed.")
        assert spoken == []
        session._command = None
        await session._flush()
        await scheduler.shutdown(1)
        assert spoken == ["Task completed."]

    asyncio.run(run())


def _clip(text: str, spoken: list[str]) -> Clip:
    """Запоминает текст синтеза и отдаёт его же как PCM."""
    spoken.append(text)
    return Clip(text.encode(), 16000)
