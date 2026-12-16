"""Нарезка речи по кадрам VAD. Сам VAD сюда не входит."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Heard:
    """Один шаг нарезки: начало речи и, когда фраза кончилась, её PCM."""

    started: bool
    pcm: bytes | None
    drop: bool


class Segmenter:
    """Собирает фразу из кадров. Числа совпадают с аудиотрактом §15."""

    def __init__(
        self,
        *,
        frame_ms: int = 20,
        pre_roll_ms: int = 300,
        silence_ms: int = 600,
        min_speech_ms: int = 200,
        max_segment_s: float = 20,
    ) -> None:
        """Запоминает длины в кадрах. Кадр короче frame_ms не принимается."""
        self._pre = max(pre_roll_ms // frame_ms, 1)
        self._silence = max(silence_ms // frame_ms, 1)
        self._min_speech = max(min_speech_ms // frame_ms, 1)
        self._max_frames = max(int(max_segment_s * 1000 / frame_ms), 1)
        self._preroll: deque[bytes] = deque(maxlen=self._pre)
        self._speech: list[bytes] = []
        self._speech_frames = 0
        self._quiet = 0
        self._active = False
        self._damaged = False

    def discard(self) -> None:
        """Бросает незаконченную фразу, не отправляя её в распознавание."""
        self._reset()

    def mark_damaged(self) -> None:
        """Помечает текущую фразу: после потери кадров её нельзя склеивать."""
        self._damaged = True

    def push(self, frame: bytes, *, speech: bool) -> Heard:
        """Добавляет кадр. Готовую фразу возвращает целиком, иначе pcm is None."""
        if not self._active:
            self._preroll.append(frame)
            if not speech:
                return Heard(False, None, False)
            self._active = True
            self._speech = list(self._preroll)
            self._speech_frames = 1
            self._quiet = 0
            return Heard(True, None, False)
        self._speech.append(frame)
        if speech:
            self._speech_frames += 1
            self._quiet = 0
        else:
            self._quiet += 1
        ended = self._quiet >= self._silence or len(self._speech) >= self._max_frames
        if not ended:
            return Heard(False, None, False)
        drop = self._damaged or self._speech_frames < self._min_speech
        pcm = b"".join(self._speech)
        self._reset()
        return Heard(False, pcm, drop)

    def _reset(self) -> None:
        """Закрывает фразу и оставляет pre-roll для следующей."""
        self._speech = []
        self._speech_frames = 0
        self._quiet = 0
        self._active = False
        self._damaged = False
        self._preroll.clear()
