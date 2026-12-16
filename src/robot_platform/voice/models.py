"""Локальные Whisper и Piper. Сеть не открывается, повторно не грузятся."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path

from robot_platform.application.logging import log_json
from robot_platform.inference.config import AsrConfig, TtsConfig
from robot_platform.voice.audio import Clip

_EXPECTED_RATE = 22050


class VoiceModels:
    """Один Whisper и один Piper на процесс."""

    def __init__(
        self,
        asr: object,
        tts: object,
        *,
        beam_size: int,
        language: str,
        prompt: str,
    ) -> None:
        """Запоминает уже открытые runtime и подсказку распознавания."""
        self._asr = asr
        self._tts = tts
        self._beam = beam_size
        self._language = language
        self._prompt = prompt

    def transcribe(self, pcm: bytes) -> str:
        """Распознаёт сегмент. Итератор Whisper дочитывается в этом же вызове."""
        numpy = importlib.import_module("numpy")
        samples = numpy.frombuffer(pcm, dtype=numpy.int16).astype(numpy.float32) / 32768
        segments, _info = self._asr.transcribe(  # type: ignore[attr-defined]
            samples,
            language=self._language,
            beam_size=self._beam,
            initial_prompt=self._prompt,
        )
        return "".join(segment.text for segment in segments).strip()

    def synthesize(
        self,
        text: str,
        *,
        limit_s: float,
        on_first: Callable[[], None] | None = None,
    ) -> Clip:
        """Синтезирует фразу целиком. Частота берётся из вывода модели."""
        chunks: list[bytes] = []
        rate = _EXPECTED_RATE
        marked = False
        for audio in self._tts.synthesize(text):  # type: ignore[attr-defined]
            raw = getattr(audio, "audio_int16_bytes", None)
            if raw is None:
                raw = bytes(getattr(audio, "audio_int16_array", b""))
            rate = int(getattr(audio, "sample_rate", rate))
            if raw:
                chunks.append(raw)
                if not marked and on_first is not None:
                    on_first()
                    marked = True
        if rate != _EXPECTED_RATE:
            log_json("voice", "частота TTS отличается от 22050", sample_rate=rate)
        pcm = b"".join(chunks)
        cap = int(rate * limit_s) * 2
        return Clip(pcm[:cap], rate)

    def close(self) -> None:
        """Отпускает runtime, если библиотека это умеет."""
        for engine in (self._asr, self._tts):
            closer = getattr(engine, "close", None)
            if closer is not None:
                closer()


def open_models(
    asr: AsrConfig, tts: TtsConfig, model_root: Path, *, prompt: str
) -> VoiceModels:
    """Открывает локальные файлы. Отсутствующий файл или пакет поднимает ошибку."""
    asr_path = model_root / asr.model_path
    tts_path = model_root / tts.model_path
    tts_config = model_root / tts.config_path
    if not asr_path.exists() or not tts_path.is_file() or not tts_config.is_file():
        raise FileNotFoundError("нет файлов ASR или TTS")
    whisper = importlib.import_module("faster_whisper")
    piper = importlib.import_module("piper_tts")
    voice_cls = piper.PiperVoice
    model = whisper.WhisperModel(
        str(asr_path),
        device=asr.device,
        compute_type=asr.compute_type,
        cpu_threads=asr.cpu_threads,
        local_files_only=True,
    )
    voice = voice_cls.load(str(tts_path), config_path=str(tts_config))
    return VoiceModels(
        model, voice, beam_size=asr.beam_size, language=asr.language, prompt=prompt
    )
