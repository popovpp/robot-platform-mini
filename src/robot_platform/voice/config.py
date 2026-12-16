"""Числовые параметры аудиотракта. Устройство здесь не называется."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class VoiceConfig(BaseModel):
    """Кадр, паузы и предел очереди воспроизведения."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    frame_ms: int = Field(gt=0)
    pre_roll_ms: int = Field(ge=0)
    silence_ms: int = Field(gt=0)
    min_speech_ms: int = Field(gt=0)
    max_segment_s: float = Field(gt=0)
    playback_limit_s: float = Field(gt=0)
    vad_mode: int = Field(ge=0, le=3)
    capture_rate: int = Field(gt=0)
    playback_rate: int = Field(gt=0)


def load_voice_config(path: Path) -> VoiceConfig:
    """Читает voice.yaml. Устройство выбирается позже, из системного умолчания."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return VoiceConfig.model_validate(loaded)
