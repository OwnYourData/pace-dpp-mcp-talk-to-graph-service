"""Sanitizing of untrusted text before it reaches a prompt."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Any

_DEFAULT_MAX_LENGTH = 500
_RAW_LENGTH_FACTOR = 8  # bounds work on absurdly large payloads
_WHITESPACE = re.compile(r"\s+")
_STRIPPED = frozenset({"Cc", "Cf", "Cn", "Co", "Cs"})


class InvalidQuestionError(ValueError):
    pass


def sanitize_question(question: Any) -> str:
    """NFKC-normalize, drop control/hidden characters, collapse whitespace, enforce the length limit."""
    if not isinstance(question, str):
        raise InvalidQuestionError("Question must be a string.")
    raw = os.getenv("QUESTION_MAX_LENGTH", "").strip()
    max_length = int(raw) if raw.isdigit() and int(raw) > 0 else _DEFAULT_MAX_LENGTH
    if len(question) > max_length * _RAW_LENGTH_FACTOR:
        raise InvalidQuestionError(f"Question exceeds {max_length} characters.")
    text = _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", question))
    text = "".join(ch for ch in text if unicodedata.category(ch) not in _STRIPPED)
    text = _WHITESPACE.sub(" ", text).strip()
    if not text:
        raise InvalidQuestionError("Question is empty.")
    if len(text) > max_length:
        raise InvalidQuestionError(f"Question exceeds {max_length} characters.")
    return text


def render_untrusted(value: Any) -> str:
    """JSON-encode untrusted data so it cannot close a delimiter or open a section."""
    return json.dumps(value, ensure_ascii=False)
