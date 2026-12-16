"""Живые Whisper и Piper. Фраза прогрева звучит в текущее устройство вывода."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from robot_platform.application.fixed_plan import Intent
from robot_platform.application.platform import _RESPONSE
from robot_platform.inference.config import load_models_config
from robot_platform.voice.audio import play_clip, probe_device

ROOT = Path(__file__).resolve().parents[2]
_WARMUP = _RESPONSE[Intent.INITIALIZE]


@pytest.mark.smoke
def test_warmup_phrase_is_spoken_and_recognized() -> None:
    """Синтезирует фразу прогрева, произносит её и распознаёт запись."""
    pytest.importorskip("faster_whisper")
    pytest.importorskip("piper_tts")
    pytest.importorskip("sounddevice")
    config = load_models_config(ROOT / "configs" / "models.yaml")
    if config.asr is None or config.tts is None:
        pytest.skip("в models.yaml нет ASR или TTS")
    asr = ROOT / config.asr.model_path
    tts = ROOT / config.tts.model_path
    tts_config = ROOT / config.tts.config_path
    if not asr.exists() or not tts.is_file() or not tts_config.is_file():
        pytest.skip("локальные файлы ASR или TTS не найдены")
    if not probe_device():
        pytest.skip("голосовое устройство недоступно")
    from robot_platform.domain.world import World
    from robot_platform.voice.lexicon import initial_prompt
    from robot_platform.voice.models import open_models

    world = World.model_validate_json(
        (ROOT / "configs" / "worlds" / "construction_site.json").read_text(
            encoding="utf-8"
        )
    )
    models = open_models(config.asr, config.tts, ROOT, prompt=initial_prompt(world))
    try:
        clip = models.synthesize(_WARMUP, limit_s=30)
        assert clip.pcm
        assert clip.sample_rate > 0
        play_clip(clip, 0, lambda: 0, threading.Event())
        text = models.transcribe(_to_capture_rate(clip.pcm, clip.sample_rate))
    finally:
        models.close()
    assert text


def _to_capture_rate(pcm: bytes, rate: int) -> bytes:
    """Приводит синтез к 16 кГц, на которых работает распознавание."""
    from robot_platform.voice.audio import resample

    return resample(pcm, rate, 16000)
