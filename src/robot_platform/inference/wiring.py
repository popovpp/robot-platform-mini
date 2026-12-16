"""Подключает профили text и voice к уже собранному стеку core."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from robot_platform.agent.planner import TextPlanner
from robot_platform.api.drive import release_waiting_tick, start_pacing
from robot_platform.application.logging import log_json
from robot_platform.composition import ManualStack
from robot_platform.config import AppConfig
from robot_platform.inference.config import load_models_config
from robot_platform.inference.llama_backend import create_llama_backend
from robot_platform.inference.manager import ModelManager
from robot_platform.inference.scheduler import Scheduler
from robot_platform.voice.audio import Clip
from robot_platform.voice.config import load_voice_config
from robot_platform.voice.lexicon import command_terms, initial_prompt
from robot_platform.voice.models import open_models
from robot_platform.voice.segmenter import Segmenter
from robot_platform.voice.session import VoiceSession


def attach_text_profile(
    stack: ManualStack, repo_root: Path, config: AppConfig
) -> ManualStack:
    """Добавляет планировщик, если GGUF читается. Иначе профиль остаётся неготовым.

    Сервер при этом может слушать: готовность ответит 503. Сеть не открывается.
    """
    models = load_models_config(repo_root / config.configs.models)
    manager = ModelManager.open(
        models.llm,
        repo_root / models.llm.model_path,
        create_llama_backend,
    )
    if not manager.ready or manager.backend is None:
        return replace(stack, manager=manager, model_ready=False)
    scheduler = Scheduler(models.scheduler, manager.backend)
    planner = TextPlanner(
        scheduler,
        stack.world,
        max_tokens=models.llm.plan_max_tokens,
        timeout_s=models.scheduler.request_timeout_s,
    )
    return replace(
        stack,
        planner=planner,
        scheduler=scheduler,
        manager=manager,
        model_ready=True,
    )


def attach_voice_profile(
    stack: ManualStack, repo_root: Path, config: AppConfig
) -> ManualStack:
    """Добавляет голос, если файлы ASR и TTS читаются. Устройство здесь не открывает.

    Нет файла модели — профиль не готов. Отказ гарнитуры решается позже и 503 не ставит.
    """
    if stack.scheduler is None or stack.planner is None or not stack.model_ready:
        return replace(stack, model_ready=False, voice=None)
    models = load_models_config(repo_root / config.configs.models)
    if models.asr is None or models.tts is None:
        return replace(stack, model_ready=False, voice=None)
    try:
        engines = open_models(
            models.asr,
            models.tts,
            repo_root,
            prompt=initial_prompt(stack.world),
        )
    except Exception as exc:  # noqa: BLE001
        log_json("voice", "голосовые модели не открылись", error=type(exc).__name__)
        return replace(stack, model_ready=False, voice=None)
    voice_config = load_voice_config(repo_root / config.configs.voice)
    holder: dict[str, VoiceSession] = {}

    def synthesize(text: str) -> Clip:
        """Синтезирует фразу и отмечает момент первого звука."""
        started = time.perf_counter()

        def mark() -> None:
            """Запоминает задержку до первого куска Piper."""
            voice = holder["voice"]
            if voice.tts_first_s is None:
                voice.tts_first_s = time.perf_counter() - started

        return engines.synthesize(
            text, limit_s=voice_config.playback_limit_s, on_first=mark
        )

    voice = VoiceSession(
        stack.application,
        stack.scheduler,
        stack.planner,
        engines.transcribe,
        synthesize,
        segmenter=Segmenter(
            frame_ms=voice_config.frame_ms,
            pre_roll_ms=voice_config.pre_roll_ms,
            silence_ms=voice_config.silence_ms,
            min_speech_ms=voice_config.min_speech_ms,
            max_segment_s=voice_config.max_segment_s,
        ),
        release=engines.close,
        vad_mode=voice_config.vad_mode,
        before_motion=lambda: start_pacing(stack),
        release_tick=lambda: release_waiting_tick(stack),
        terms=command_terms(stack.world),
    )
    holder["voice"] = voice
    return replace(stack, voice=voice, model_ready=True)
