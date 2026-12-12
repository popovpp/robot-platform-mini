"""Пути и лимиты моделей. Секции ASR и TTS нужны только голосу."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class LlmConfig(BaseModel):
    """Параметры локальной LLM. Файл открывается только по этому пути."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_path: str
    n_threads: int = Field(gt=0)
    n_ctx: int = Field(gt=0)
    n_batch: int = Field(gt=0)
    n_gpu_layers: int = Field(ge=0)
    plan_max_tokens: int = Field(gt=0)
    response_max_tokens: int = Field(gt=0)


class SchedulerConfig(BaseModel):
    """Очередь inference. Одновременно выполняется один вызов."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_concurrent_inference: int
    queue_size: int = Field(ge=1)
    request_timeout_s: float = Field(gt=0)

    @field_validator("max_concurrent_inference")
    @classmethod
    def single_slot(cls, value: int) -> int:
        """Оставляет один слот, как требует срез."""
        if value != 1:
            raise ValueError("max_concurrent_inference остаётся 1")
        return value


class AsrConfig(BaseModel):
    """Путь ASR. Профиль text этот блок не загружает."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_path: str
    device: str
    compute_type: str
    cpu_threads: int = Field(gt=0)
    beam_size: int = Field(gt=0)
    language: str


class TtsConfig(BaseModel):
    """Путь TTS. Профиль text этот блок не загружает."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_path: str
    config_path: str


class ModelsConfig(BaseModel):
    """Файл models.yaml. Голосовые секции можно не указывать."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    llm: LlmConfig
    scheduler: SchedulerConfig
    asr: AsrConfig | None = None
    tts: TtsConfig | None = None


def load_models_config(path: Path) -> ModelsConfig:
    """Читает models.yaml. Скачивания файла модели здесь нет."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ModelsConfig.model_validate(loaded)
