"""Очередь inference и загрузка модели без живого GGUF."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

from robot_platform.domain.errors import InferenceUnavailable
from robot_platform.inference.config import (
    LlmConfig,
    SchedulerConfig,
    load_models_config,
)
from robot_platform.inference.files import check_model
from robot_platform.inference.llama_backend import LlamaBackend
from robot_platform.inference.manager import ModelManager
from robot_platform.inference.scheduler import PRIORITY_ASR, PRIORITY_LLM, Scheduler

ROOT = Path(__file__).resolve().parents[2]


class HoldBackend:
    """Блокирует первый вызов, пока тест не отпустит поток."""

    def __init__(self, reply: str = "{}") -> None:
        """Готовит защёлку и пустой список промптов."""
        self.reply = reply
        self.prompts: list[str] = []
        self.started = 0
        self.finished = 0
        self.closed = False
        self.release = threading.Event()
        self.entered = threading.Event()

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Входит в слот. Первый вызов ждёт release, остальные сразу отвечают."""
        del max_tokens
        self.started += 1
        self.prompts.append(prompt)
        if self.started == 1:
            self.entered.set()
            self.release.wait()
        self.finished += 1
        return self.reply

    def close(self) -> None:
        """Отмечает штатную выгрузку."""
        self.closed = True


class SlowBackend:
    """Спит в потоке backend дольше бюджета запроса."""

    def __init__(self, delay_s: float) -> None:
        """Запоминает задержку."""
        self.delay_s = delay_s
        self.started = 0
        self.finished = 0

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Занимает слот на delay_s и возвращает пустой объект."""
        del prompt, max_tokens
        self.started += 1
        time.sleep(self.delay_s)
        self.finished += 1
        return "{}"

    def close(self) -> None:
        """Выгружать нечего."""


def test_models_yaml_matches_the_text_profile() -> None:
    """Рабочий models.yaml хранит лимиты среза и пути голоса."""
    config = load_models_config(ROOT / "configs" / "models.yaml")
    assert config.llm.model_path == "models/llm/Qwen3-1.7B-Q4_K_M.gguf"
    assert config.llm.n_threads == 4
    assert config.llm.n_ctx == 2048
    assert config.llm.n_batch == 512
    assert config.llm.n_gpu_layers == 0
    assert config.llm.plan_max_tokens == 384
    assert config.llm.response_max_tokens == 96
    assert config.scheduler.max_concurrent_inference == 1
    assert config.scheduler.queue_size == 10
    assert config.scheduler.request_timeout_s == 60
    assert config.asr is not None
    assert config.asr.model_path == "models/asr/whisper-tiny"
    assert config.asr.cpu_threads == 2
    assert config.asr.beam_size == 3
    assert config.asr.language == "en"
    assert config.tts is not None
    assert config.tts.model_path == "models/tts/en/en_US-lessac-medium.onnx"


def test_missing_model_does_not_call_the_factory(tmp_path: Path) -> None:
    """Отсутствующий файл не создаёт runtime и не открывает сеть."""

    def factory(llm: LlmConfig, model_file: Path) -> HoldBackend:
        """Падает, если менеджер всё же решил грузить модель."""
        del llm, model_file
        raise AssertionError("загрузка не должна начаться")

    manager = ModelManager.open(_llm(), tmp_path / "missing.gguf", factory)
    assert manager.ready is False
    assert manager.loads == 0
    assert manager.backend is None


def test_model_is_loaded_once(tmp_path: Path) -> None:
    """Фабрика вызывается один раз на процесс."""
    path = tmp_path / "model.gguf"
    path.write_bytes(b"not a real model")
    calls = 0

    def factory(llm: LlmConfig, model_file: Path) -> SlowBackend:
        """Считает создания runtime."""
        nonlocal calls
        del llm
        assert model_file == path
        calls += 1
        return SlowBackend(0)

    manager = ModelManager.open(_llm(), path, factory)
    assert manager.ready is True
    assert manager.loads == 1
    assert calls == 1
    assert manager.backend is not None
    manager.backend.complete("ещё раз", max_tokens=8)
    assert calls == 1
    manager.close()
    assert manager.backend is None


def test_llama_backend_source_does_not_download() -> None:
    """В backend нет клиента сети: модель берётся только с диска."""
    source = (
        ROOT / "src" / "robot_platform" / "inference" / "llama_backend.py"
    ).read_text(encoding="utf-8")
    for token in ("urllib", "requests", "huggingface", "http://", "https://"):
        assert token not in source


def test_diagnostics_log_keeps_the_response_as_json(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Разобранный ответ пишется объектом. Не-JSON остаётся строкой."""
    body = '{"intent": "ACTION", "actions": []}'

    def handler(**_kwargs: object) -> dict[str, object]:
        return {
            "choices": [{"message": {"content": body}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3},
        }

    backend = LlamaBackend.__new__(LlamaBackend)
    backend._model = type("Model", (), {})()
    backend._model.chat_handler = handler
    with caplog.at_level("INFO", logger="robot_platform.inference"):
        assert (
            backend.complete("Rules\nCommand: inspect eastern wing", max_tokens=8)
            == body
        )
    fields = getattr(caplog.records[-1], "fields", {})
    assert fields["response"] == {"intent": "ACTION", "actions": []}
    assert fields["command"] == "inspect eastern wing"

    def plain(**_kwargs: object) -> dict[str, object]:
        return {
            "choices": [{"message": {"content": "не json"}, "finish_reason": "stop"}],
            "usage": None,
        }

    backend._model.chat_handler = plain
    with caplog.at_level("INFO", logger="robot_platform.inference"):
        backend.complete("Command: x", max_tokens=1)
    assert getattr(caplog.records[-1], "fields", {})["response"] == "не json"


def test_prepare_models_reports_a_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Скрипт подготовки говорит, куда положить GGUF, и сам его не качает."""
    path = tmp_path / "Qwen3-1.7B-Q4_K_M.gguf"
    assert check_model(path) == 1
    assert "положите Qwen3-1.7B-Q4_K_M.gguf" in capsys.readouterr().out
    path.write_bytes(b"gguf")
    assert check_model(path) == 0


def test_eleventh_request_is_rejected_without_a_second_slot() -> None:
    """Один вызов идёт, девять ждут, одиннадцатый получает переполнение."""

    async def run() -> None:
        backend = HoldBackend()
        scheduler = _scheduler(backend, queue_size=10)
        scheduler.start()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        first = asyncio.create_task(_submit(scheduler, "run", deadline))
        await asyncio.to_thread(backend.entered.wait)
        waiting = [
            asyncio.create_task(_submit(scheduler, f"wait-{index}", deadline))
            for index in range(9)
        ]
        await asyncio.sleep(0.05)
        with pytest.raises(InferenceUnavailable, match="очередь"):
            await _submit(scheduler, "overflow", deadline)
        assert backend.started == 1
        backend.release.set()
        await first
        await asyncio.gather(*waiting)
        assert backend.started == 10
        await scheduler.shutdown(1)

    asyncio.run(run())


def test_queue_length_counts_jobs_that_have_not_entered_the_slot() -> None:
    """Пока слот занят, метрика считает только ещё не начатые запросы."""

    async def run() -> None:
        backend = HoldBackend()
        scheduler = _scheduler(backend, queue_size=10)
        scheduler.start()
        deadline = asyncio.get_running_loop().time() + 5
        first = asyncio.create_task(_submit(scheduler, "run", deadline))
        await asyncio.to_thread(backend.entered.wait)
        assert scheduler.inference_queue_length == 0
        waiting = asyncio.create_task(_submit(scheduler, "wait", deadline))
        await asyncio.sleep(0.05)
        assert scheduler.inference_queue_length == 1
        backend.release.set()
        await first
        await waiting
        assert scheduler.inference_queue_length == 0
        assert scheduler.inference_queue_wait_s is not None
        assert scheduler.inference_queue_wait_s > 0
        await scheduler.shutdown(1)

    asyncio.run(run())


def test_timeout_keeps_the_slot_until_the_backend_returns() -> None:
    """Отмена ожидания не пускает следующий вызов, пока поток не закончил."""

    async def run() -> None:
        backend = SlowBackend(0.3)
        scheduler = _scheduler(backend, queue_size=10)
        scheduler.start()
        deadline = asyncio.get_running_loop().time() + 0.05
        with pytest.raises(InferenceUnavailable, match="время"):
            await _submit(scheduler, "slow", deadline)
        assert backend.started == 1
        assert backend.finished == 0
        nxt = asyncio.create_task(
            _submit(scheduler, "next", asyncio.get_running_loop().time() + 2)
        )
        await asyncio.sleep(0.05)
        assert backend.started == 1
        await nxt
        assert backend.finished == 2
        assert scheduler.inference_s is not None
        await scheduler.shutdown(1)

    asyncio.run(run())


def test_higher_priority_runs_before_the_earlier_lower_one() -> None:
    """ASR обгоняет уже стоящий в очереди LLM. Слот по-прежнему один."""

    async def run() -> None:
        backend = HoldBackend("ok")
        scheduler = _scheduler(backend, queue_size=10)
        scheduler.start()
        deadline = asyncio.get_running_loop().time() + 5
        first = asyncio.create_task(_submit(scheduler, "hold", deadline))
        await asyncio.to_thread(backend.entered.wait)
        low = asyncio.create_task(
            scheduler.submit(
                "low", max_tokens=8, priority=PRIORITY_LLM, deadline=deadline
            )
        )
        high = asyncio.create_task(
            scheduler.submit(
                "high", max_tokens=8, priority=PRIORITY_ASR, deadline=deadline
            )
        )
        await asyncio.sleep(0.05)
        backend.release.set()
        await first
        await high
        await low
        assert backend.prompts[1] == "high"
        assert backend.prompts[2] == "low"
        await scheduler.shutdown(1)

    asyncio.run(run())


def test_drop_pending_cancels_only_queued_jobs() -> None:
    """Barge-in снимает очередь. Идущий backend доигрывает."""

    async def run() -> None:
        backend = HoldBackend("ok")
        scheduler = _scheduler(backend, queue_size=10)
        scheduler.start()
        deadline = asyncio.get_running_loop().time() + 5
        first = asyncio.create_task(_submit(scheduler, "hold", deadline))
        await asyncio.to_thread(backend.entered.wait)
        waiting = asyncio.create_task(_submit(scheduler, "wait", deadline))
        await asyncio.sleep(0.05)
        assert scheduler.inference_queue_length == 1
        scheduler.drop_pending()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert scheduler.inference_queue_length == 0
        backend.release.set()
        assert await first == "ok"
        assert backend.started == 1
        await scheduler.shutdown(1)

    asyncio.run(run())


def test_drop_pending_can_keep_another_priority() -> None:
    """Снятие распознаваний оставляет ждущий план в очереди."""

    async def run() -> None:
        backend = HoldBackend("ok")
        scheduler = _scheduler(backend, queue_size=10)
        scheduler.start()
        deadline = asyncio.get_running_loop().time() + 5
        first = asyncio.create_task(_submit(scheduler, "hold", deadline))
        await asyncio.to_thread(backend.entered.wait)
        waiting_asr = asyncio.create_task(
            scheduler.run(lambda: "asr", priority=PRIORITY_ASR, deadline=deadline)
        )
        waiting_plan = asyncio.create_task(_submit(scheduler, "plan", deadline))
        await asyncio.sleep(0.05)
        scheduler.drop_pending(priority=PRIORITY_ASR)
        with pytest.raises(asyncio.CancelledError):
            await waiting_asr
        assert scheduler.inference_queue_length == 1
        backend.release.set()
        assert await first == "ok"
        assert await waiting_plan == "ok"
        await scheduler.shutdown(1)

    asyncio.run(run())


def test_shutdown_timeout_does_not_unload_the_model() -> None:
    """Не успевший backend оставляет модель загруженной."""

    async def run() -> None:
        backend = HoldBackend()
        scheduler = _scheduler(backend, queue_size=10)
        scheduler.start()
        deadline = asyncio.get_running_loop().time() + 5
        job = asyncio.create_task(_submit(scheduler, "hold", deadline))
        await asyncio.to_thread(backend.entered.wait)
        assert await scheduler.shutdown(0.05) is False
        assert backend.closed is False
        backend.release.set()
        await job
        assert scheduler._worker is not None
        await scheduler._worker

    asyncio.run(run())


def _scheduler(backend: HoldBackend | SlowBackend, *, queue_size: int) -> Scheduler:
    """Собирает очередь с одним слотом вокруг подставного backend."""
    config = SchedulerConfig(
        max_concurrent_inference=1,
        queue_size=queue_size,
        request_timeout_s=15,
    )
    return Scheduler(config, backend)


async def _submit(scheduler: Scheduler, prompt: str, deadline: float) -> str:
    """Ставит вызов LLM в очередь."""
    return await scheduler.submit(
        prompt, max_tokens=8, priority=PRIORITY_LLM, deadline=deadline
    )


def _llm() -> LlmConfig:
    """Минимальный конфиг LLM для менеджера."""
    return LlmConfig(
        model_path="models/llm/Qwen3-1.7B-Q4_K_M.gguf",
        n_threads=2,
        n_ctx=2048,
        n_batch=128,
        n_gpu_layers=0,
        plan_max_tokens=384,
        response_max_tokens=96,
    )
