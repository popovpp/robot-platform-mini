"""Один голосовой ход: команды, кеш звука и уведомление о задаче."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

from robot_platform.application.fixed_plan import Intent
from robot_platform.application.logging import log_json
from robot_platform.application.platform import _RESPONSE, spoken_for
from robot_platform.domain.errors import DomainError, PlanRejected
from robot_platform.domain.task import TERMINAL, TaskSource, TaskStatus
from robot_platform.inference.scheduler import (
    PRIORITY_ASR,
    PRIORITY_LLM,
    PRIORITY_TTS,
    Scheduler,
)
from robot_platform.voice.audio import (
    FRAME_BYTES,
    Clip,
    Ring,
    active_devices,
    play_clip,
    probe_device,
    report_text_mode,
    start_capture,
)
from robot_platform.voice.lexicon import mentions_command
from robot_platform.voice.route import command_kind
from robot_platform.voice.segmenter import Segmenter

_JOB_S = 120.0
_INVALID_COMMAND = "Invald command"
_INVALID_JSON = "Ivalid command json object"


class VoiceSession:
    """Слушает гарнитуру и произносит фразы. При отказе устройства молчит."""

    def __init__(
        self,
        application: Any,
        scheduler: Scheduler,
        planner: Any,
        transcribe: Callable[[bytes], str],
        synthesize: Callable[[str], Clip],
        *,
        segmenter: Segmenter | None = None,
        detect: Callable[[bytes], bool] | None = None,
        play: Callable[[Clip, int, Callable[[], int], threading.Event], None]
        | None = None,
        release: Callable[[], None] | None = None,
        vad_mode: int = 2,
        before_motion: Callable[[], None] | None = None,
        release_tick: Callable[[], Awaitable[None]] | None = None,
        terms: frozenset[str] | None = None,
    ) -> None:
        """Связывает приложение, слот и уже загруженные модели."""
        self.application = application
        self._scheduler = scheduler
        self._planner = planner
        self._transcribe = transcribe
        self._synthesize = synthesize
        self._segmenter = segmenter or Segmenter()
        self._detect = detect
        self._play_clip = play or play_clip
        self._release = release
        self._vad_mode = vad_mode
        self._before_motion = before_motion
        self._release_tick = release_tick
        self._terms = terms if terms is not None else frozenset()
        self.ring = Ring(FRAME_BYTES * 100)
        self.enabled = False
        self.epoch = 0
        self.cache: Clip | None = None
        self.asr_s: float | None = None
        self.tts_first_s: float | None = None
        self.tts_s: float | None = None
        self.barge_in_s: float | None = None
        self._cache_epoch = -1
        self._command: int | None = None
        self._producer: object | None = None
        self._notices: deque[str] = deque()
        self._voiced_notice: str | None = None
        self._playing = False
        self._mouth = asyncio.Lock()
        self._abort = threading.Event()
        self._stream: Any = None
        self._listen: asyncio.Task[None] | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._devices: tuple[Any, Any] | None = None
        self._segment = 0
        self._course = 0

    async def open(self) -> bool:
        """Проверяет устройство и начинает захват. False оставляет режим text."""
        self._event_loop = asyncio.get_running_loop()
        self.application._announce = self._schedule_notice
        if not probe_device():
            self.enabled = False
            return False
        self._devices = active_devices()
        try:
            self._stream = start_capture(self.ring)
        except Exception as exc:  # noqa: BLE001
            report_text_mode(type(exc).__name__)
            self.enabled = False
            return False
        self.enabled = True
        if self._detect is None:
            self._detect = _webrtc(self._vad_mode)
        self._listen = asyncio.create_task(self._capture())
        return True

    async def close(self) -> None:
        """Останавливает захват и плеер."""
        self.enabled = False
        self.application._announce = None
        self._abort.set()
        if self._listen is not None:
            self._listen.cancel()
            with suppress(asyncio.CancelledError):
                await self._listen
            self._listen = None
        stream = self._stream
        if stream is not None:
            stream.stop()
            stream.close()
            self._stream = None
        if self._release is not None:
            self._release()
            self._release = None

    async def speak(self, text: str, epoch: int | None = None) -> None:
        """Синтезирует фразу один раз и кладёт её в кеш."""
        if not text or not self.enabled:
            return
        if epoch is None:
            epoch = self.epoch
        await self._speak(text, epoch, store=True)

    def _schedule_notice(self, text: str) -> None:
        """Ставит уведомление задачи в цикл, не произнося его из чужого потока."""
        loop = self._event_loop
        if not self.enabled or loop is None:
            return

        def launch() -> None:
            """Ставит произнесение в цикл приложения."""
            if self._event_loop is not None:
                self._event_loop.create_task(self._enqueue(text))

        loop.call_soon_threadsafe(launch)

    async def _enqueue(self, text: str) -> None:
        """Запоминает уведомление и говорит его, когда рот свободен.

        Отмена, уже сказанная до нового плана, второй раз не ставится.
        """
        if text == self._voiced_notice:
            self._voiced_notice = None
            return
        self._notices.append(text)
        await self._flush()

    def _cut_playback(self) -> None:
        """Гасит текущую реплику. Очередь модели и задачу не трогает."""
        started = time.perf_counter()
        self.epoch += 1
        self._abort.set()
        self.barge_in_s = time.perf_counter() - started

    async def _capture(self) -> None:
        """Читает кадры и отдаёт готовую фразу в распознавание."""
        while self.enabled:
            frame = await asyncio.to_thread(self.ring.wait, FRAME_BYTES, 0.2)
            if not self.enabled:
                return
            if frame is None or active_devices() != self._devices:
                await self._follow_device()
                continue
            if frame == b"":
                self._segmenter.mark_damaged()
                continue
            speech = False if self._detect is None else self._detect(frame)
            heard = self._segmenter.push(frame, speech=speech)
            if heard.pcm is None or heard.drop:
                continue
            self._segment += 1
            log_json(
                "voice",
                "сегмент принят",
                segment=self._segment,
                duration_ms=len(heard.pcm) // 32,
            )
            asyncio.create_task(self._on_segment(heard.pcm, self._segment))

    async def _follow_device(self) -> None:
        """Переоткрывает вход, если система сменила активное устройство."""
        current = active_devices()
        if current == self._devices:
            return
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.ring.clear()
        self._segmenter.discard()
        if not probe_device():
            self.enabled = False
            return
        self._devices = active_devices()
        try:
            self._stream = start_capture(self.ring)
        except Exception as exc:  # noqa: BLE001
            report_text_mode(type(exc).__name__)
            self.enabled = False

    async def _on_segment(self, pcm: bytes, segment: int) -> None:
        """Распознаёт фразу. Шум план не снимает. Проверенная фраза сменяет ход.

        Более поздний сегмент выбрасывает это распознавание.
        План, вернувшийся после смены хода, задачу не создаёт.
        """
        if segment < self._segment:
            return
        self._scheduler.drop_pending(priority=PRIORITY_ASR)
        started = time.perf_counter()
        try:
            text = await self._scheduler.run(
                lambda: self._transcribe(pcm),
                priority=PRIORITY_ASR,
                deadline=self._deadline(),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log_json("voice", "ход прерван", error=type(exc).__name__)
            return
        self.asr_s = time.perf_counter() - started
        if segment < self._segment or not isinstance(text, str):
            return
        phrase = _normalize_phrase(text)
        if not phrase:
            return
        kind = command_kind(phrase)
        if kind == "stop":
            await self._stop()
            return
        if kind == "repeat":
            await self._play_cached(self.epoch)
            return
        if kind == "cancel":
            await self._cancel_phrase()
            return
        if kind == "unlock":
            await self._unlock()
            return
        if not mentions_command(phrase, self._terms):
            log_json("voice", "неверная команда", phrase=phrase)
            await self._speak(_INVALID_COMMAND, self.epoch, store=True)
            return
        self._course += 1
        course = self._course
        self._scheduler.drop_pending(priority=PRIORITY_LLM)
        self._cut_playback()
        self._command = course
        try:
            task = getattr(self.application, "task", None)
            running = task is not None and task.status not in TERMINAL
            await self._cancel_motion()
            if running:
                await self._speak_cancellation(course, task)
            if course != self._course:
                return
            plan = await self._planner.plan(phrase)
            if course != self._course:
                return
            await self._wait_until_idle()
            if course != self._course:
                return
            accepted = await self.application.open_command(
                plan,
                description=phrase,
                source=TaskSource.VOICE,
                before_motion=self._before_motion,
            )
            if course != self._course:
                return
            await self._speak(spoken_for(accepted), self.epoch, store=True)
        except PlanRejected as exc:
            log_json("voice", "неверный json плана", phrase=phrase, error=str(exc))
            await self._speak(_INVALID_JSON, self.epoch, store=True)
            return
        except DomainError as exc:
            if str(exc) == "MOTION_LATCHED":
                log_json("voice", "блокировка не даёт начать движение", phrase=phrase)
                return
            log_json("voice", "ход прерван", error=type(exc).__name__)
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log_json("voice", "ход прерван", error=type(exc).__name__)
            return
        finally:
            if self._command == course:
                self._command = None
            await self._flush()

    async def _cancel_phrase(self) -> None:
        """Просит отмену текущей задачи и произносит её уведомление.

        В модель фраза не идёт. Новая задача не открывается.
        """
        self._course += 1
        course = self._course
        self._scheduler.drop_pending(priority=PRIORITY_LLM)
        task = getattr(self.application, "task", None)
        running = task is not None and task.status not in TERMINAL
        if not running:
            return
        self._cut_playback()
        self._command = course
        try:
            await self._cancel_motion()
            await self._speak_cancellation(course, task)
        finally:
            if self._command == course:
                self._command = None
            await self._flush()

    async def _unlock(self) -> None:
        """Снимает latch команды stop и сразу произносит уведомление.

        В модель фраза не идёт. Речь ждёт закрытия уже открытого клипа.
        """
        self._course += 1
        self._scheduler.drop_pending(priority=PRIORITY_LLM)
        unlock = getattr(self.application, "unlock", None)
        if unlock is None:
            return
        try:
            notice = unlock()
        except DomainError as exc:
            log_json("voice", "блокировка не снята", error=str(exc))
            return
        if not isinstance(notice, str) or not notice:
            return
        await self._speak(notice, self.epoch, store=True)

    async def _stop(self) -> None:
        """Снимает ожидающие заявки и ставит latch. В модель не идёт."""
        self._course += 1
        self._scheduler.drop_pending()
        self._cut_playback()
        await self.application.emergency_stop()
        if self._release_tick is not None:
            await self._release_tick()
        await self._speak(_RESPONSE[Intent.STOP], self.epoch, store=True)

    async def _speak_cancellation(self, course: int, task: Any) -> None:
        """Произносит отмену поездки в слоте TTS до генерации нового плана."""
        await self._wait_until_idle()
        if course != self._course:
            return
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        if task.status is not TaskStatus.CANCELLED:
            return
        notice = task.notice
        if not isinstance(notice, str) or not notice:
            return
        if not self._drop_queued(notice):
            self._voiced_notice = notice
        await self._speak(notice, self.epoch, store=True)

    async def _cancel_motion(self) -> None:
        """Просит отмену без latch и отпускает tick, которого ждёт проезд."""
        cancel = getattr(self.application, "cancel_current_task", None)
        if cancel is None:
            return
        await cancel()
        if self._release_tick is not None:
            await self._release_tick()

    async def _wait_until_idle(self) -> None:
        """Ждёт терминальный статус, чтобы новая команда получила право движения."""
        while True:
            task = getattr(self.application, "task", None)
            if task is None or task.status in TERMINAL:
                return
            if self._release_tick is not None:
                await self._release_tick()
            else:
                await asyncio.sleep(0.01)

    async def _play_cached(self, epoch: int) -> None:
        """Играет первый синтез. Повторный вызов модели не делает."""
        if self.cache is None or self._producer is not None or epoch != self.epoch:
            return
        await self._play(self.cache, epoch)
        await self._flush()

    async def _speak(self, text: str, epoch: int, *, store: bool) -> None:
        """Занимает слот TTS, пока producer не собрал весь клип."""
        token = object()
        self._producer = token
        started = time.perf_counter()
        clip: Clip | None = None
        try:
            clip = await self._scheduler.run(
                lambda: self._synthesize(text),
                priority=PRIORITY_TTS,
                deadline=self._deadline(),
            )
        except Exception:  # noqa: BLE001
            return
        finally:
            if self._producer is token:
                self._producer = None
        self.tts_s = time.perf_counter() - started
        if self.tts_first_s is None:
            self.tts_first_s = self.tts_s
        if not isinstance(clip, Clip) or not clip.pcm:
            return
        if store and epoch >= self._cache_epoch:
            self.cache = clip
            self._cache_epoch = epoch
        if epoch != self.epoch:
            return
        await self._play(clip, epoch)
        await self._flush()

    async def _play(self, clip: Clip, epoch: int) -> None:
        """Ждёт закрытия предыдущего клипа и играет этот, пока ход тот же."""
        async with self._mouth:
            if epoch != self.epoch:
                return
            self._abort.clear()
            self._playing = True
            try:
                await asyncio.to_thread(
                    self._play_clip, clip, epoch, lambda: self.epoch, self._abort
                )
            finally:
                self._playing = False

    async def _flush(self) -> None:
        """Произносит уведомление задачи после текущей реплики."""
        if (
            not self.enabled
            or not self._notices
            or self._playing
            or self._command is not None
            or self._producer is not None
        ):
            return
        text = self._notices.popleft()
        await self._speak(text, self.epoch, store=True)

    def _drop_queued(self, text: str) -> bool:
        """Убирает одну такую фразу из очереди. False — её там не было."""
        try:
            self._notices.remove(text)
        except ValueError:
            return False
        return True

    def _deadline(self) -> float:
        """Общий запас на один вызов ASR или TTS."""
        return asyncio.get_running_loop().time() + _JOB_S


def _normalize_phrase(text: str) -> str:
    """Убирает запятые и точки и приводит фразу к нижнему регистру."""
    cleaned = text.strip().casefold().replace(",", "").replace(".", "")
    return " ".join(cleaned.split())


def startup_line(plan: dict[str, Any] | None) -> str | None:
    """Фраза прогрева звучит только после принятого INITIALIZE."""
    if plan is None or plan.get("intent") != Intent.INITIALIZE.value:
        return None
    return _RESPONSE[Intent.INITIALIZE]


def _webrtc(mode: int) -> Callable[[bytes], bool]:
    """Собирает WebRTC VAD. Кадр 20 мс — его штатная длина."""
    import importlib

    vad = importlib.import_module("webrtcvad").Vad(mode)

    def detect(frame: bytes) -> bool:
        """Возвращает, есть ли речь в кадре 16 кГц."""
        return bool(vad.is_speech(frame, 16000))

    return detect
