"""Слова команд: скилы, зоны и точки. Шум без них в модель не идёт."""

from __future__ import annotations

import re

from robot_platform.domain.world import World
from robot_platform.skills.registry import SkillSpec, skill_registry

_TOKEN = re.compile(r"[a-z0-9]+")
_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)


_FILLER = frozenset({"the", "and"})
# Слова слота в алиасе. В готовую фразу вместо них подставляется имя из мира.
_SLOT_WORDS = frozenset({"a", "an", "the", "named"})


def tokens(text: str) -> set[str]:
    """Режет фразу на слова.

    Слова короче двух букв отбрасывает, числа оставляет.
    Служебные the и and в каталог и в проверку фразы не входят.
    """
    found = _TOKEN.findall(text.casefold().replace("_", " "))
    return {
        part
        for part in found
        if part not in _FILLER and (part.isdigit() or len(part) >= 2)
    }


def command_terms(world: World) -> frozenset[str]:
    """Собирает слова алиасов, скилов, зон и точек.

    Номер, который уже стоит в имени или ключе точки, добавляется и словом.
    """
    chunks = [
        text
        for spec in skill_registry().values()
        for text in (spec.name, *spec.aliases)
    ]
    for waypoint in world.waypoints:
        chunks.append(waypoint.waypoint_id)
        chunks.append(waypoint.name)
    for area in world.areas:
        chunks.append(area.area_id)
    text = " ".join(chunks)
    words = tokens(text)
    words.update(_spoken_numbers(text))
    return frozenset(words)


def initial_prompt(world: World) -> str:
    """Собирает подсказку Whisper из словаря и фраз всех алиасов.

    Точка и зона подставляются в алиас из текущего мира.
    """
    commands = _common_commands(world)
    vocabulary = _format_rows(_vocabulary_rows(commands))
    examples = _format_commands(commands)
    return (
        f"\nRobot command vocabulary:\n{vocabulary}\n\nCommon commands:\n{examples}\n"
    )


def _common_commands(world: World) -> list[str]:
    """Собирает фразу на каждый алиас. Точка и зона подставляются из мира."""
    lines: list[str] = []
    for spec in skill_registry().values():
        targets = _targets(spec, world)
        for alias in spec.aliases:
            if targets is None:
                lines.append(alias.casefold())
                continue
            head = _alias_head(alias, spec)
            lines.extend(f"{head} {target}".strip() for target in targets)
    return lines


def _targets(spec: SkillSpec, world: World) -> list[str] | None:
    """Имена точек или зон, если алиас ждёт такой параметр."""
    if "waypoint_id" in spec.required:
        return [_speak(point.name) for point in world.waypoints]
    if "area_id" in spec.required:
        return [_speak(area.area_id) for area in world.areas]
    return None


def _alias_head(alias: str, spec: SkillSpec) -> str:
    """Отрезает слово слота и оставляет глагол алиаса."""
    slot = "waypoint" if "waypoint_id" in spec.required else "area"
    words = alias.casefold().split()
    if slot not in words:
        return alias.casefold()
    head = [word for word in words[: words.index(slot)] if word not in _SLOT_WORDS]
    return " ".join(head)


def _vocabulary_rows(commands: list[str]) -> list[list[str]]:
    """Слова фраз в порядке появления, перенесённые примерно по 40 знаков."""
    words: list[str] = []
    seen: set[str] = set()
    for command in commands:
        for word in command.split():
            if word in _FILLER or word in seen:
                continue
            seen.add(word)
            words.append(word)
    rows: list[list[str]] = []
    row: list[str] = []
    for word in words:
        trial = ", ".join([*row, word]) + ","
        if row and len(trial) > 42:
            rows.append(row)
            row = [word]
        else:
            row.append(word)
    if row:
        rows.append(row)
    return rows


def _speak(text: str) -> str:
    """Делает из ключа или имени фразу: подчёркивания в пробелы, числа словами."""
    parts: list[str] = []
    for raw in text.replace("_", " ").split():
        word = raw.casefold()
        if word.isdigit():
            parts.append(_cardinal_phrase(int(word)))
        else:
            parts.append(word)
    return " ".join(parts)


def _cardinal_phrase(value: int) -> str:
    """Собирает числительное одной фразой. Длинный номер остаётся цифрами."""
    if value < 0 or value > 999:
        return str(value)
    if value < 20:
        return _ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        if ones:
            return f"{_TENS[tens]} {_ONES[ones]}"
        return _TENS[tens]
    hundreds, rest = divmod(value, 100)
    phrase = f"{_ONES[hundreds]} hundred"
    if rest:
        return f"{phrase} {_cardinal_phrase(rest)}"
    return phrase


def _format_rows(rows: list[list[str]]) -> str:
    """Склеивает строки словаря запятыми. Последняя заканчивается точкой."""
    lines: list[str] = []
    last = len(rows) - 1
    for index, row in enumerate(rows):
        tail = "." if index == last else ","
        lines.append(", ".join(row) + tail)
    return "\n".join(lines)


def _format_commands(commands: list[str]) -> str:
    """Ставит каждую фразу на свою строку. Последняя заканчивается точкой."""
    if not commands:
        return ""
    lines = [f"{command}," for command in commands[:-1]]
    lines.append(f"{commands[-1]}.")
    return "\n".join(lines)


def mentions_command(text: str, terms: frozenset[str]) -> bool:
    """Истина, если каждое слово фразы есть в каталоге."""
    words = tokens(text)
    return bool(words) and words <= terms


def _spoken_numbers(text: str) -> set[str]:
    """Английские слова для чисел, которые уже написаны в каталоге."""
    spoken: set[str] = set()
    for part in tokens(text):
        if part.isdigit():
            spoken.update(_cardinal_words(int(part)))
    return spoken


def _cardinal_words(value: int) -> set[str]:
    """Слова числа от 0 до 999. Более длинный номер остаётся цифрами."""
    if value < 0 or value > 999:
        return set()
    if value < 20:
        return {_ONES[value]}
    if value < 100:
        tens, ones = divmod(value, 10)
        words = {_TENS[tens]}
        if ones:
            words.add(_ONES[ones])
        return words
    hundreds, rest = divmod(value, 100)
    words = {_ONES[hundreds], "hundred"}
    if rest:
        words.update(_cardinal_words(rest))
    return words
