"""Две генерации плана. Вторая получает ошибку валидатора, а не тот же промпт."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from pydantic import ValidationError

from robot_platform.application.fixed_plan import (
    parse_fixed_plan,
    validate_fixed_plan,
)
from robot_platform.application.logging import log_json
from robot_platform.domain.errors import DomainError, InferenceUnavailable, PlanRejected
from robot_platform.domain.world import World
from robot_platform.inference.scheduler import PRIORITY_LLM, Scheduler
from robot_platform.skills.registry import SkillSpec, skill_registry

_MAX_ACTIONS = 6
WARMUP_COMMAND = "Warm up"
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL)
_PLACEHOLDER = {
    "area_id": "<area>",
    "waypoint_id": "<waypoint>",
    "task_id": "<id>",
}

MAIN_PROMPT = (
    """
ACTION EXTRACTION RULES:

Extract only actions explicitly requested by the user.

Do not create additional actions to help, prepare, complete,
or improve the requested task.

Do not infer intermediate navigation steps.

Find all the actions that are explicitly contained in the command.
Make json object with all the actions.

Skill mapping:
- Inspect an area -> inspect_area
- Return to base -> return_to_base
- Get robot state -> get_robot_state
- Get battery status -> get_battery_status
- Navigate to waypoint -> navigate_to_waypoint
- Return to base -> return_to_base
- Stop robot -> stop_robot
- Get task status -> get_task_status
- Cancel current task -> cancel_current_task
- Go to a named waypoint -> navigate_to_waypoint
- Warm up -> warm_up

Areas mapping:
- Eastern wing -> eastern_wing
- North yard -> north_yard
- Central block -> central_block
- Western wing -> western_wing

Waypoints mapping:
- Base -> base
- Near base -> near_base
- Eastern entrance -> eastern_entrance
- Eastern waypoint 1 -> eastern_waypoint_1
- Eastern waypoint 2 -> eastern_waypoint_2
- Eastern waypoint 3 -> eastern_waypoint_3

INTENT CLASSIFICATION:

Classify the command using these rules in the exact order:

1. If the user explicitly requests an immediate robot stop:
   - intent = "STOP"
   - actions = [{"skill": "stop_robot", "parameters": {}}]
   - clarification_question = null

2. If the user requests a warm up:
   - intent = "INITIALIZE"
   - actions = [{"skill": "warm_up", "parameters": {}}]
   - clarification_question = null

3. If the user requests one or more executable skills,
   and the command is not an immediate stop and not a warm up:
   - intent = "ACTION"
   - actions contains all explicitly requested skills
   - clarification_question = null

4. If the requested action or its target cannot be determined:
   - intent = "CLARIFICATION"
   - actions = []
   - clarification_question contains one specific question

5. If the command cannot be interpreted:
   - intent = "UNKNOWN"
   - actions = []
   - clarification_question = null

IMPORTANT:
- STOP is a separate intent, not an ACTION.
- stop_robot must never appear in an ACTION plan.
- STOP must contain exactly one stop_robot action.
- Never classify an immediate stop command as ACTION.
- Do not ask for clarification for an explicit stop command.
- inspect_area already handles navigation inside the area.
- return_to_base is a complete action by itself.
- Never add navigate_to_waypoint before or after inspect_area
  unless the user explicitly requests a waypoint.
- Never add actions that are not explicitly requested.
- intent is a category, NOT a skill name.
- Never put a skill name or user command in intent.

Output:
- Preserve the user's action order.
- Return exactly one JSON object.
- Do not add explanations or questions outside the JSON.  
"""
    "Fields: intent, actions, clarification_question. "
    "intent is one of ACTION, STOP, INITIALIZE, CLARIFICATION, UNKNOWN. "
    "Each action has skill and parameters. "
)


def _request_prompt(text: str, world: World) -> str:
    """Собирает первый промпт: схема, реестр, выбор intent и команда."""
    return f"{MAIN_PROMPT}{_catalog(world)}\n{_parameter_templates()}\nCommand: {text}"


def _repair_prompt(text: str, rejected: str, error: str) -> str:
    """Собирает новый промпт исправления с ожидаемыми ключами parameters."""
    return (
        "The previous answer was rejected and must be fixed.\n"
        f"Command: {text}\n"
        f"Rejected JSON: {rejected}\n"
        f"Validator error: {error}\n"
        f"{_expected_keys(rejected)}\n"
        "Return one new JSON plan object and nothing else."
    )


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
        """Запоминает очередь, мир и бюджет обеих генераций вместе."""
        self._scheduler = scheduler
        self._world = world
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s
        self._max_actions = max_actions

    async def plan(self, text: str) -> dict[str, Any]:
        """Возвращает словарь плана. Две неудачи поднимают PlanRejected."""
        self._scheduler.start()
        deadline = asyncio.get_running_loop().time() + self._timeout_s
        raw = await self._scheduler.submit(
            _request_prompt(text, self._world),
            max_tokens=self._max_tokens,
            priority=PRIORITY_LLM,
            deadline=deadline,
        )
        if _declared_intent(raw) == "INITIALIZE":
            try:
                return self._accept(raw)
            except PlanInvalid as exc:
                log_json("agent", "план INITIALIZE отклонён", error=str(exc))
                raise PlanRejected("План не прошёл проверку.") from exc
        try:
            return self._accept(raw)
        except PlanInvalid as first:
            repaired = await self._scheduler.submit(
                _repair_prompt(text, raw, str(first)),
                max_tokens=self._max_tokens,
                priority=PRIORITY_LLM,
                deadline=deadline,
            )
            try:
                return self._accept(repaired)
            except PlanInvalid as second:
                log_json(
                    "agent",
                    "план отклонён после двух генераций",
                    error=str(second),
                )
                raise PlanRejected("План не прошёл проверку.") from second

    async def warm_up(self) -> dict[str, Any] | None:
        """Один запрос «Warm up» заполняет KV-кэш. Задачу не создаёт.

        Ошибка прогрева наружу не поднимается: сервер остаётся доступен.
        None значит, что фразу прогрева произносить не нужно.
        """
        try:
            return await self.plan(WARMUP_COMMAND)
        except (PlanRejected, InferenceUnavailable) as exc:
            log_json("agent", "прогрев модели не удался", error=type(exc).__name__)
            return None

    def _accept(self, raw: str) -> dict[str, Any]:
        """Проверяет один JSON. Ошибка содержит skills и ключи мира."""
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


def _declared_intent(raw: str) -> str | None:
    """Возвращает intent, если ответ — один JSON-объект. Иначе None."""
    try:
        payload = extract_json_object(raw)
    except DomainError:
        return None
    intent = payload.get("intent")
    if isinstance(intent, str):
        return intent
    return None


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


def _expected_keys(rejected: str) -> str:
    """Ключи parameters skills из отклонённого JSON. Иначе все шаблоны."""
    registry = skill_registry()
    lines = [
        f"{name}: parameters {_parameter_shape(registry[name])}"
        for name in _rejected_skills(rejected)
        if name in registry
    ]
    if not lines:
        return _parameter_templates()
    return "Expected keys: " + "; ".join(lines) + "."


def _rejected_skills(rejected: str) -> list[str]:
    """Имена skills из actions, если отклонённый текст — один JSON-объект."""
    try:
        payload = extract_json_object(rejected)
    except DomainError:
        return []
    actions = payload.get("actions")
    if not isinstance(actions, list):
        return []
    names: list[str] = []
    for action in actions:
        if not isinstance(action, dict):
            continue
        skill = action.get("skill")
        if isinstance(skill, str) and skill not in names:
            names.append(skill)
    return names


def _explain(exc: BaseException, world: World) -> str:
    """Добавляет к ошибке валидатора допустимые skills и ключи мира."""
    return f"{exc} {_catalog(world)}"


def _catalog(world: World) -> str:
    """Перечисляет реестр skills, точки и зоны текущего мира."""
    skills = ", ".join(sorted(skill_registry()))
    points = ", ".join(item.waypoint_id for item in world.waypoints)
    areas = ", ".join(item.area_id for item in world.areas)
    return f"Allowed skills: {skills}. Waypoints: {points}. Areas: {areas}."
