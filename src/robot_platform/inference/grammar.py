"""JSON Schema for deterministic RobotPlan generation."""

from typing import Any


def _object(properties: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(properties or {}),
        "additionalProperties": False,
    }


def _skill(
    name: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _object(
        {
            "skill": {
                "type": "string",
                "const": name,
            },
            "parameters": parameters or _object(),
        }
    )


# Exact parameter contracts from the current Planner prompt.

SKILL_SCHEMAS = [
    _skill("get_battery_status"),
    _skill("get_robot_state"),
    _skill(
        "get_task_status",
        _object(
            {
                "task_id": {
                    "type": "string",
                    "minLength": 1,
                },
            }
        ),
    ),
    _skill(
        "inspect_area",
        _object(
            {
                "area_id": {
                    "type": "string",
                    "enum": [
                        "eastern_wing",
                        "north_yard",
                        "central_block",
                        "western_wing",
                    ],
                },
            }
        ),
    ),
    _skill(
        "navigate_to_waypoint",
        _object(
            {
                "waypoint_id": {
                    "type": "string",
                    "enum": [
                        "base",
                        "near_base",
                        "eastern_entrance",
                        "eastern_waypoint_1",
                        "eastern_waypoint_2",
                        "eastern_waypoint_3",
                    ],
                },
            }
        ),
    ),
    _skill("return_to_base"),
    _skill("cancel_current_task"),
    _skill("stop_robot"),
    _skill("warm_up"),
]


def _plan_variant(
    intent: str,
    actions: dict[str, Any],
    clarification: dict[str, Any],
) -> dict[str, Any]:
    return _object(
        {
            "intent": {
                "type": "string",
                "const": intent,
            },
            "actions": actions,
            "clarification_question": clarification,
        }
    )


PLAN_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": [
                "ACTION",
                "STOP",
                "INITIALIZE",
                "CLARIFICATION",
                "UNKNOWN",
            ],
        },
        "actions": {
            "type": "array",
            "minItems": 0,
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "skill": {
                        "type": "string",
                        "enum": [
                            "cancel_current_task",
                            "get_battery_status",
                            "get_robot_state",
                            "get_task_status",
                            "inspect_area",
                            "navigate_to_waypoint",
                            "return_to_base",
                            "stop_robot",
                            "warm_up",
                        ],
                    },
                    "parameters": {
                        "type": "object",
                    },
                },
                "required": [
                    "skill",
                    "parameters",
                ],
                "additionalProperties": False,
            },
        },
        "clarification_question": {
            "type": ["string", "null"],
        },
    },
    "required": [
        "intent",
        "actions",
        "clarification_question",
    ],
    "additionalProperties": False,
}
