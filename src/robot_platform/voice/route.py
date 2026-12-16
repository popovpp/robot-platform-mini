"""Короткие команды, которые не идут в планировщик."""

from __future__ import annotations


def command_kind(text: str) -> str:
    """Возвращает stop, repeat, cancel, unlock или plan."""
    words = "".join(ch if ch.isalpha() or ch.isspace() else " " for ch in text)
    phrase = " ".join(words.casefold().split())
    if phrase == "stop robot":
        return "stop"
    if phrase == "repeat":
        return "repeat"
    if phrase == "cancel current task":
        return "cancel"
    if phrase == "unlock":
        return "unlock"
    return "plan"
