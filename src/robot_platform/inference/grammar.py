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
    "oneOf": [
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["intent", "actions", "clarification_question"],
            "properties": {
                "intent": {"type": "string", "enum": ["ACTION"]},
                "actions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 6,
                    "items": {
                        "anyOf": [
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["skill", "parameters"],
                                "properties": {
                                    "skill": {
                                        "type": "string",
                                        "enum": [
                                            "get_robot_state",
                                            "get_battery_status",
                                            "return_to_base",
                                            "cancel_current_task",
                                        ],
                                    },
                                    "parameters": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {},
                                    },
                                },
                            },
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["skill", "parameters"],
                                "properties": {
                                    "skill": {
                                        "type": "string",
                                        "enum": ["navigate_to_waypoint"],
                                    },
                                    "parameters": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["waypoint_id"],
                                        "properties": {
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
                                            }
                                        },
                                    },
                                },
                            },
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["skill", "parameters"],
                                "properties": {
                                    "skill": {
                                        "type": "string",
                                        "enum": ["inspect_area"],
                                    },
                                    "parameters": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["area_id"],
                                        "properties": {
                                            "area_id": {
                                                "type": "string",
                                                "enum": ["eastern_wing"],
                                            }
                                        },
                                    },
                                },
                            },
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["skill", "parameters"],
                                "properties": {
                                    "skill": {
                                        "type": "string",
                                        "enum": ["get_task_status"],
                                    },
                                    "parameters": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["task_id"],
                                        "properties": {
                                            "task_id": {
                                                "type": "string",
                                                "minLength": 1,
                                            }
                                        },
                                    },
                                },
                            },
                        ]
                    },
                },
                "clarification_question": {"type": "null"},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["intent", "actions", "clarification_question"],
            "properties": {
                "intent": {"type": "string", "enum": ["INITIALIZE"]},
                "actions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["skill", "parameters"],
                        "properties": {
                            "skill": {"type": "string", "enum": ["warm_up"]},
                            "parameters": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {},
                            },
                        },
                    },
                },
                "clarification_question": {"type": "null"},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["intent", "actions", "clarification_question"],
            "properties": {
                "intent": {"type": "string", "enum": ["CLARIFICATION"]},
                "actions": {"type": "array", "maxItems": 0},
                "clarification_question": {"type": "string", "minLength": 1},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["intent", "actions", "clarification_question"],
            "properties": {
                "intent": {"type": "string", "enum": ["UNKNOWN"]},
                "actions": {"type": "array", "maxItems": 0},
                "clarification_question": {"type": "null"},
            },
        },
    ]
}
