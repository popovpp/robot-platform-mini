"""Кольцо захвата, проверка устройства и воспроизведение готового PCM."""

from __future__ import annotations

import importlib
import logging
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from robot_platform.application.logging import log_json

_TEXT_MODE = "голосовое устройство недоступно, приложение работает в режиме text"
_CAPTURE_RATE = 16000
_FRAME_SAMPLES = 320
FRAME_BYTES = _FRAME_SAMPLES * 2


@dataclass(frozen=True)
class Clip:
    """Один синтез: PCM и частота, которую вернула модель."""

    pcm: bytes
    sample_rate: int


class Ring:
    """Потокобезопасный буфер. Callback пишет сюда и больше ничего не делает."""

    def __init__(self, capacity: int) -> None:
        """Готовит буфер заданной вместимости в байтах."""
        self._capacity = capacity
        self._buf = bytearray()
        self._ready = threading.Condition()
        self.overflow = False

    def write(self, data: bytes) -> None:
        """Добавляет кадры. Лишнее вытесняет и помечает переполнение."""
        with self._ready:
            self._buf.extend(data)
            if len(self._buf) > self._capacity:
                self.overflow = True
                del self._buf[: len(self._buf) - self._capacity]
            self._ready.notify()

    def clear(self) -> None:
        """Сбрасывает накопленное после смены устройства."""
        with self._ready:
            self._buf.clear()
            self.overflow = False

    def wait(self, size: int, timeout: float) -> bytes | None:
        """Ждёт кадр. Пустой bytes значит, что кадры были потеряны."""
        with self._ready:
            ready = self._ready.wait_for(
                lambda: self.overflow or len(self._buf) >= size, timeout
            )
            if not ready:
                return None
            if self.overflow:
                self.overflow = False
                self._buf.clear()
                return b""
            out = bytes(self._buf[:size])
            del self._buf[:size]
            return out


def resample(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Линейно переводит mono s16le на другую частоту."""
    if src_rate == dst_rate or not pcm:
        return pcm
    count = len(pcm) // 2
    src = memoryview(pcm).cast("h")
    dst_count = max(int(count * dst_rate / src_rate), 1)
    out = bytearray(dst_count * 2)
    dest = memoryview(out).cast("h")
    for index in range(dst_count):
        pos = index * src_rate / dst_rate
        left = int(pos)
        right = min(left + 1, count - 1)
        frac = pos - left
        sample = src[left] * (1 - frac) + src[right] * frac
        dest[index] = int(max(-32768, min(32767, sample)))
    return bytes(out)


def report_text_mode(reason: str) -> None:
    """Пишет заметное сообщение: голоса нет, остаётся текстовый режим."""
    logging.getLogger("robot_platform.voice").error("%s (%s)", _TEXT_MODE, reason)
    print(_TEXT_MODE, file=sys.stderr, flush=True)


def probe_device(open_device: Callable[[], str] | None = None) -> bool:
    """Молча открывает текущие вход и выход. Неудача переводит процесс в text.

    open_device подменяется в тесте. Боевой вызов открывает системные устройства.
    """
    try:
        name = _open_defaults() if open_device is None else open_device()
    except Exception as exc:  # noqa: BLE001
        report_text_mode(type(exc).__name__)
        return False
    log_json("voice", "устройство открыто", device=name)
    return True


def _open_defaults() -> str:
    """Открывает и сразу закрывает текущие системные вход и выход."""
    sd = importlib.import_module("sounddevice")

    capture = start_capture(Ring(FRAME_BYTES * 8))
    playback = None
    try:
        playback, _rate = open_output(22050)
        entered, leaving = sd.default.device
        source = str(sd.query_devices(entered, "input")["name"])
        sink = str(sd.query_devices(leaving, "output")["name"])
        return f"{source} / {sink}"
    finally:
        capture.stop()
        capture.close()
        if playback is not None:
            playback.stop()
            playback.close()


def _started(stream: Any) -> Any:
    """Запускает поток и закрывает его, если старт не удался."""
    try:
        stream.start()
    except Exception:
        stream.close()
        raise
    return stream


def start_capture(ring: Ring) -> Any:
    """Открывает текущий вход на 16 кГц либо на его частоте с пересчётом."""
    sd = importlib.import_module("sounddevice")

    def write_direct(indata: bytes, frames: int, time: object, status: object) -> None:
        """Кладёт кадр 16 кГц в кольцо без пересчёта."""
        del frames, time, status
        ring.write(bytes(indata))

    try:
        return _started(
            sd.RawInputStream(
                samplerate=_CAPTURE_RATE,
                channels=1,
                dtype="int16",
                blocksize=_FRAME_SAMPLES,
                callback=write_direct,
            )
        )
    except Exception:  # noqa: BLE001
        native = int(
            sd.query_devices(sd.default.device[0], "input")["default_samplerate"]
        )

        def write_native(
            indata: bytes, frames: int, time: object, status: object
        ) -> None:
            """Кладёт пересчитанные до 16 кГц байты в кольцо."""
            del frames, time, status
            raw = bytes(indata)
            ring.write(
                raw if native == _CAPTURE_RATE else resample(raw, native, _CAPTURE_RATE)
            )

        return _started(
            sd.RawInputStream(
                samplerate=native,
                channels=1,
                dtype="int16",
                callback=write_native,
            )
        )


def open_output(rate: int) -> tuple[Any, int]:
    """Открывает выход на заданной частоте либо на частоте устройства."""
    sd = importlib.import_module("sounddevice")

    try:
        return _started(
            sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16")
        ), rate
    except Exception:  # noqa: BLE001
        native = int(
            sd.query_devices(sd.default.device[1], "output")["default_samplerate"]
        )
        stream = _started(
            sd.RawOutputStream(samplerate=native, channels=1, dtype="int16")
        )
        return stream, native


def active_devices() -> tuple[object, object]:
    """Возвращает текущую пару системных устройств."""
    sd = importlib.import_module("sounddevice")

    entered, leaving = sd.default.device
    return entered, leaving


def play_clip(
    clip: Clip,
    epoch: int,
    current: Callable[[], int],
    abort: threading.Event,
) -> None:
    """Пишет PCM в текущий выход, пока ход не сменился."""
    stream, rate = open_output(clip.sample_rate)
    pcm = (
        clip.pcm
        if rate == clip.sample_rate
        else resample(clip.pcm, clip.sample_rate, rate)
    )
    try:
        block = max(rate // 50, 1) * 2
        offset = 0
        while offset < len(pcm):
            if abort.is_set() or current() != epoch:
                return
            stream.write(pcm[offset : offset + block])
            offset += block
    finally:
        stream.stop()
        stream.close()
