"""Одна генерация плана. Неудачный JSON отклоняется и пишется в журнал."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from pydantic import ValidationError

from robot_platform.application.fixed_plan import (
    Intent,
    parse_fixed_plan,
    validate_fixed_plan,
)
from robot_platform.application.logging import log_json
from robot_platform.domain.errors import DomainError, InferenceUnavailable, PlanRejected
from robot_platform.domain.world import World
from robot_platform.inference.scheduler import PRIORITY_LLM, Scheduler
from robot_platform.skills.registry import SkillSpec, skill_registry
from robot_platform.voice.route import command_kind

_MAX_ACTIONS = 6
WARMUP_COMMAND = "Warm up"
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL)
_PLACEHOLDER = {
    "area_id": "<area>",
    "waypoint_id": "<waypoint>",
    "task_id": "<id>",
}


_RULES_BEFORE = """
ACTION EXTRACTION:

Identify every operation explicitly requested by the user.

For each requested operation:
- Map it to the corresponding registered skill.
- Extract its required parameters.
- Create exactly one action for that operation.

MULTIPLE ACTIONS:
- A command may request multiple independent operations.
- Each operation MUST have its own action in the actions array.
- Preserve the order in which operations are requested.
- Words such as "and", "then", and "after that" can connect multiple operations.
- Do not omit an operation because another skill performs related internal work.

Do not invent actions, intermediate navigation steps, or preparation steps.
A location, area, or waypoint is a parameter, not an action.
"""

_RULES_AFTER = """
INTENT CLASSIFICATION:

Classify the command using these rules in this exact order:

1. WARM UP:
   intent = "INITIALIZE"
   actions = [{"skill": "warm_up", "parameters": {}}]
   clarification_question = null

2. EXECUTABLE OPERATIONS:
   If one or more executable skills are explicitly requested:
   intent = "ACTION"
   actions = all corresponding actions in the user's original order
   clarification_question = null

3. INSUFFICIENT INFORMATION:
   If an operation or its required target cannot be determined:
   intent = "CLARIFICATION"
   actions = []
   clarification_question = one specific question

4. UNRECOGNIZED COMMAND:
   intent = "UNKNOWN"
   actions = []
   clarification_question = null

SKILL RULES:
- inspect_area handles navigation inside the area.
- return_to_base is a complete action.
- Never add navigate_to_waypoint before or after inspect_area
  unless the user explicitly requests a waypoint.
- A request to inspect an area and then return to base
  requires TWO actions:
  1. inspect_area
  2. return_to_base

OUTPUT:
- intent must be one of ACTION, INITIALIZE, CLARIFICATION, UNKNOWN.
- Each action must contain skill and parameters.
- For ACTION, include every explicitly requested operation.
- Preserve the original operation order.
- Return exactly one JSON object.
- Do not output explanations outside JSON.
""" + (
    "Fields: intent, actions, clarification_question. "
    "intent is one of ACTION, INITIALIZE, CLARIFICATION, UNKNOWN. "
    "Each action has skill and parameters. "
)


def _mappings(world: World) -> str:
    """Фразы скилов, зон и точек. Команды без плана в список не входят."""
    skills = [
        f"- {alias} -> {spec.name}"
        for spec in skill_registry().values()
        for alias in spec.aliases
        if command_kind(alias) == "plan"
    ]
    areas = [
        f"- {area.area_id.replace('_', ' ').capitalize()} -> {area.area_id}"
        for area in world.areas
    ]
    points = [f"- {point.name} -> {point.waypoint_id}" for point in world.waypoints]
    return (
        "Skill mapping:\n"
        + "\n".join(skills)
        + "\n\nAreas mapping:\n"
        + "\n".join(areas)
        + "\n\nWaypoints mapping:\n"
        + "\n".join(points)
        + "\n"
    )


def _request_prompt(text: str, world: World) -> str:
    """Собирает первый промпт: схема, реестр, выбор intent и команда."""
    prompt = f"{_RULES_BEFORE}{_mappings(world)}{_RULES_AFTER}"
    return f"{prompt}{_catalog(world)}\n{_parameter_templates()}\nCommand: {text}"


class PlanInvalid(DomainError):
    """Ответ модели не разобран или не прошёл валидатор."""


class TextPlanner:
    """Собирает план из текста. Готовое поле plan сюда не попадает."""

    def __init__(
        self,
        scheduler: Scheduler,
        world: World,
        *,
        max_tokens: int,
        timeout_s: float,
        max_actions: int = _MAX_ACTIONS,
    ) -> None:
        """Запоминает очередь, мир и бюджет одной генерации."""
        self._scheduler = scheduler
        self._world = world
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s
        self._max_actions = max_actions

    async def plan(self, text: str) -> dict[str, Any]:
        """Возвращает словарь плана. Неудачный JSON поднимает PlanRejected."""
        self._scheduler.start()
        deadline = asyncio.get_running_loop().time() + self._timeout_s
        raw = await self._scheduler.submit(
            _request_prompt(text, self._world),
            max_tokens=self._max_tokens,
            priority=PRIORITY_LLM,
            deadline=deadline,
        )
        try:
            return self._accept(raw)
        except PlanInvalid as exc:
            log_json("agent", "план отклонён", error=str(exc))
            raise PlanRejected("План не прошёл проверку.") from exc

    async def warm_up(self) -> dict[str, Any] | None:
        """Один запрос «Warm up». Задачу не создаёт.

        Ошибка прогрева наружу не поднимается: сервер остаётся доступен.
        None значит, что фразу прогрева произносить не нужно.
        """
        log_json("agent", "=== прогрев начат ===", command=WARMUP_COMMAND)
        try:
            plan = await self.plan(WARMUP_COMMAND)
        except (PlanRejected, InferenceUnavailable) as exc:
            log_json(
                "agent",
                "=== прогрев завершён ===",
                status="failed",
                error=type(exc).__name__,
            )
            return None
        log_json(
            "agent",
            "=== прогрев завершён ===",
            status="ok",
            intent=str(plan.get("intent")),
        )
        return plan

    def _accept(self, raw: str) -> dict[str, Any]:
        """Проверяет один JSON. Ошибка содержит intent, skills и ключи мира."""
        try:
            payload = extract_json_object(raw)
            plan = parse_fixed_plan(payload)
            validate_fixed_plan(plan, self._world)
            if len(plan.actions) > self._max_actions:
                raise DomainError(f"plan has more than {self._max_actions} actions")
        except (ValidationError, DomainError) as exc:
            if isinstance(exc, (InferenceUnavailable, PlanRejected, PlanInvalid)):
                raise
            raise PlanInvalid(_explain(exc, self._world)) from exc
        return payload


def extract_json_object(text: str) -> Any:
    """Берёт один JSON-объект. Единственное markdown-ограждение снимает."""
    stripped = text.strip()
    fenced = _FENCE.fullmatch(stripped)
    if fenced is not None:
        stripped = fenced.group(1).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise DomainError(f"response is not a single JSON object: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise DomainError("response is not a JSON object")
    return value


def _parameter_templates() -> str:
    """Шаблоны parameters из реестра. Значения — плейсхолдеры, не пример плана."""
    registry = skill_registry()
    lines: list[str] = []
    has_empty = False
    for name in sorted(registry):
        spec = registry[name]
        if spec.required or spec.optional:
            lines.append(f"{name}: parameters {_parameter_shape(spec)}")
        else:
            has_empty = True
    if has_empty:
        lines.append("other skills: parameters {}")
    return "Parameter templates:\n" + "\n".join(lines)


def _parameter_shape(spec: SkillSpec) -> str:
    """Собирает объект parameters. Пустой набор ключей даёт {}."""
    keys = sorted(spec.required | spec.optional)
    if not keys:
        return "{}"
    fields = ", ".join(f'"{key}": "{_PLACEHOLDER.get(key, "<value>")}"' for key in keys)
    return "{" + fields + "}"


def _explain(exc: BaseException, world: World) -> str:
    """Добавляет к ошибке допустимые intent, skills и ключи мира."""
    received = _received_intent(exc)
    if received is None:
        return f"{exc} {_catalog(world)}"
    return f"invalid intent {received!r}. {exc} {_catalog(world)}"


def _received_intent(exc: BaseException) -> str | None:
    """Возвращает недопустимое значение intent из ошибки разбора."""
    if not isinstance(exc, ValidationError):
        return None
    for item in exc.errors():
        if "intent" not in item.get("loc", ()):
            continue
        value = item.get("input")
        if isinstance(value, str):
            return value
    return None


def _catalog(world: World) -> str:
    """Перечисляет допустимые intent, skills, точки и зоны текущего мира."""
    intents = ", ".join(member.value for member in Intent)
    skills = ", ".join(sorted(skill_registry()))
    points = ", ".join(item.waypoint_id for item in world.waypoints)
    areas = ", ".join(item.area_id for item in world.areas)
    return (
        f"Allowed intents: {intents}. Allowed skills: {skills}. "
        f"Waypoints: {points}. Areas: {areas}."
    )
