"""Живой прогон набора команд через планировщик. Обычный pytest его не запускает.

Печать отчёта обходит захват pytest. Запуск:

    uv run pytest -m smoke tests/smoke/test_llm_commands.py
"""

from __future__ import annotations

import asyncio
import importlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from robot_platform.agent.planner import TextPlanner
from robot_platform.composition import build_manual_stack
from robot_platform.domain.errors import InferenceUnavailable, PlanRejected
from robot_platform.inference.backend import TextBackend
from robot_platform.inference.config import LlmConfig, load_models_config
from robot_platform.inference.llama_backend import create_llama_backend
from robot_platform.inference.manager import ModelManager
from robot_platform.inference.scheduler import Scheduler

ROOT = Path(__file__).resolve().parents[2]
_COMMAND_TIMEOUT_S = 180.0

_COMMANDS: tuple[tuple[int, str, dict[str, Any]], ...] = (
    (
        0,
        "Warm up",
        {
            "intent": "INITIALIZE",
            "actions": [{"skill": "warm_up", "parameters": {}}],
            "clarification_question": None,
        },
    ),
    (
        1,
        "Inspect the eastern wing.",
        {
            "intent": "ACTION",
            "actions": [
                {"skill": "inspect_area", "parameters": {"area_id": "eastern_wing"}}
            ],
            "clarification_question": None,
        },
    ),
    (
        3,
        "Inspect the eastern wing and return to base.",
        {
            "intent": "ACTION",
            "actions": [
                {"skill": "inspect_area", "parameters": {"area_id": "eastern_wing"}},
                {"skill": "return_to_base", "parameters": {}},
            ],
            "clarification_question": None,
        },
    ),
    (
        4,
        "Go to eastern waypoint 2.",
        {
            "intent": "ACTION",
            "actions": [
                {
                    "skill": "navigate_to_waypoint",
                    "parameters": {"waypoint_id": "eastern_waypoint_2"},
                }
            ],
            "clarification_question": None,
        },
    ),
    (
        5,
        "Get battery status",
        {
            "intent": "ACTION",
            "actions": [{"skill": "get_battery_status", "parameters": {}}],
            "clarification_question": None,
        },
    ),
    (
        6,
        "Stop the robot immediately.",
        {
            "intent": "STOP",
            "actions": [{"skill": "stop_robot", "parameters": {}}],
            "clarification_question": None,
        },
    ),
    (
        7,
        "Cancel the current task.",
        {
            "intent": "ACTION",
            "actions": [{"skill": "cancel_current_task", "parameters": {}}],
            "clarification_question": None,
        },
    ),
    (
        8,
        "Inspect the eastern wing and then go to eastern entrance.",
        {
            "intent": "ACTION",
            "actions": [
                {"skill": "inspect_area", "parameters": {"area_id": "eastern_wing"}},
                {
                    "skill": "navigate_to_waypoint",
                    "parameters": {"waypoint_id": "eastern_entrance"},
                },
            ],
            "clarification_question": None,
        },
    ),
    (
        9,
        "Go to eastern waypoint 3.",
        {
            "intent": "ACTION",
            "actions": [
                {
                    "skill": "navigate_to_waypoint",
                    "parameters": {"waypoint_id": "eastern_waypoint_3"},
                }
            ],
            "clarification_question": None,
        },
    ),
)


@dataclass
class _Row:
    """Одна строка отчёта: команда, ожидание и то, что вернула модель."""

    number: int
    command: str
    expected: dict[str, Any]
    actual: dict[str, Any] | None
    error: str | None
    seconds: float
    generations: int
    request_seconds: list[float]

    @property
    def matched(self) -> bool:
        """План совпал с ожидаемым и валидатор его принял."""
        return self.error is None and _normalize(self.actual) == _normalize(
            self.expected
        )


class _CountingBackend:
    """Считает вызовы complete и время каждого. Текст генерирует внутренний backend."""

    def __init__(self, inner: TextBackend) -> None:
        """Запоминает уже прогретый runtime."""
        self._inner = inner
        self.calls = 0
        self.durations: list[float] = []

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Увеличивает счётчик, замеряет вызов и возвращает ответ модели."""
        self.calls += 1
        started = time.perf_counter()
        try:
            return self._inner.complete(prompt, max_tokens=max_tokens)
        finally:
            self.durations.append(time.perf_counter() - started)

    def warmup(self) -> None:
        """Прогрев уже сделан при загрузке."""

    def close(self) -> None:
        """Закрытие остаётся у ModelManager."""


@pytest.mark.smoke
def test_llm_command_set_prints_a_report(capsys: pytest.CaptureFixture[str]) -> None:
    """Прогоняет набор команд и печатает отчёт. Несовпадение роняет тест."""
    config = load_models_config(ROOT / "configs" / "models.yaml")
    model_file = ROOT / config.llm.model_path
    if not model_file.is_file():
        pytest.skip("нет файла модели")
    try:
        importlib.import_module("llama_cpp")
    except ImportError:
        pytest.skip("llama_cpp не установлен")

    def factory(llm: LlmConfig, path: Path) -> TextBackend:
        """Создаёт один runtime для всего набора."""
        del llm
        return create_llama_backend(config.llm, path)

    manager = ModelManager.open(config.llm, model_file, factory)
    if not manager.ready or manager.backend is None:
        pytest.skip("модель не загрузилась")
    counter = _CountingBackend(manager.backend)
    stack = build_manual_stack(ROOT, mode="manual")
    scheduler_config = config.scheduler.model_copy(
        update={"request_timeout_s": _COMMAND_TIMEOUT_S}
    )
    scheduler = Scheduler(scheduler_config, counter)
    planner = TextPlanner(
        scheduler,
        stack.world,
        max_tokens=config.llm.plan_max_tokens,
        timeout_s=_COMMAND_TIMEOUT_S,
    )
    rows, finished = asyncio.run(_ask_all(planner, scheduler, counter))
    if finished:
        manager.close()
    report = _report(rows)
    with capsys.disabled():
        print(report, flush=True)
    missed = [row.number for row in rows if not row.matched]
    initialize = next(row for row in rows if row.number == 0)
    assert initialize.generations == 1, report
    assert not missed, report


async def _ask_all(
    planner: TextPlanner, scheduler: Scheduler, counter: _CountingBackend
) -> tuple[list[_Row], bool]:
    """Спрашивает модель по очереди и останавливает планировщик в том же цикле."""
    rows: list[_Row] = []
    try:
        await planner.warm_up()
        for number, command, expected in _COMMANDS:
            before = counter.calls
            timed = len(counter.durations)
            started = time.perf_counter()
            actual: dict[str, Any] | None = None
            error: str | None = None
            try:
                actual = await planner.plan(command)
            except (PlanRejected, InferenceUnavailable) as exc:
                error = f"{type(exc).__name__}: {exc}"
            rows.append(
                _Row(
                    number=number,
                    command=command,
                    expected=expected,
                    actual=actual,
                    error=error,
                    seconds=time.perf_counter() - started,
                    generations=counter.calls - before,
                    request_seconds=list(counter.durations[timed:]),
                )
            )
    finally:
        finished = await scheduler.shutdown(30)
    return rows, finished


def _report(rows: list[_Row]) -> str:
    """Собирает текстовый отчёт по всему набору."""
    lines = ["LLM command report", ""]
    for row in rows:
        mark = "совпало" if row.matched else "не совпало"
        lines.append(f"{row.number}. {row.command}")
        lines.append(
            f"   {row.seconds:.1f} с всего, генераций {row.generations}, {mark}"
        )
        if row.request_seconds:
            for index, elapsed in enumerate(row.request_seconds, start=1):
                lines.append(f"   запрос {index}: {elapsed:.1f} с")
        elif row.generations:
            lines.append("   замер запроса не завершился до конца ожидания")
        lines.append(f"   ожидалось: {_brief(row.expected)}")
        if row.error is not None:
            lines.append(f"   получено: {row.error}")
        else:
            lines.append(f"   получено: {_brief(row.actual)}")
        lines.append("")
    matched = sum(1 for row in rows if row.matched)
    lines.append(f"совпало {matched} из {len(rows)}")
    return "\n".join(lines)


def _brief(plan: dict[str, Any] | None) -> str:
    """Сжимает план в одну строку: intent и skills с параметрами."""
    if plan is None:
        return "—"
    actions = plan.get("actions")
    parts: list[str] = []
    if isinstance(actions, list):
        for action in actions:
            if not isinstance(action, dict):
                continue
            skill = str(action.get("skill"))
            parameters = action.get("parameters")
            if isinstance(parameters, dict) and parameters:
                shown = ", ".join(f"{key}={value}" for key, value in parameters.items())
                parts.append(f"{skill}({shown})")
            else:
                parts.append(f"{skill}()")
    body = " -> ".join(parts) if parts else "[]"
    question = plan.get("clarification_question")
    suffix = f" question={question!r}" if question else ""
    return f"{plan.get('intent')} {body}{suffix}"


def _normalize(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    """Сравнивает intent, действия и вопрос. Прочие ключи игнорирует."""
    if plan is None:
        return None
    return {
        "intent": plan.get("intent"),
        "actions": plan.get("actions"),
        "clarification_question": plan.get("clarification_question"),
    }
