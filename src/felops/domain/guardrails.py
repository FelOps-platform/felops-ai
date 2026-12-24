"""Domain models for synchronous input and output guardrail checks."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints, model_validator

from felops.domain.agent import DEFAULT_SUB_AGENT_ID, AgentConfig

_NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_BILINGUAL_CONSTRAINT_RE = re.compile(
    r"\b(?:english\s+(?:and|or)\s+arabic|arabic\s+(?:and|or)\s+english|"
    r"both\s+english\s+and\s+arabic|either\s+english\s+or\s+arabic|"
    r"bilingual|match\s+the\s+customer'?s\s+language)\b|"
    r"(?:العربيه\s+والانجليزيه|الانجليزيه\s+والعربيه|"
    r"بالعربيه\s+والانجليزيه|بالانجليزيه\s+والعربيه|"
    r"ثنائي\s+اللغه|كلا\s+اللغتين)"
)

_EN_ONLY_CONSTRAINT_RE = re.compile(
    r"\b(?:english\s+only|only\s+in\s+english|strictly\s+in\s+english|"
    r"exclusively\s+in\s+english|"
    r"always\s+(?:respond|reply|answer|write)\s+in\s+english|"
    r"(?:respond|reply|answer|write)\s+only\s+in\s+english)\b|"
    r"(?:بالانجليزيه\s+فقط|باللغه\s+الانجليزيه\s+فقط|انجليزي\s+فقط|"
    r"دائما\s+بالانجليزيه|دائما\s+باللغه\s+الانجليزيه)"
)

_AR_ONLY_CONSTRAINT_RE = re.compile(
    r"\b(?:arabic\s+only|only\s+in\s+arabic|strictly\s+in\s+arabic|"
    r"exclusively\s+in\s+arabic|"
    r"always\s+(?:respond|reply|answer|write)\s+in\s+arabic|"
    r"(?:respond|reply|answer|write)\s+only\s+in\s+arabic)\b|"
    r"(?:بالعربيه\s+فقط|باللغه\s+العربيه\s+فقط|عربي\s+فقط|"
    r"دائما\s+بالعربيه|دائما\s+باللغه\s+العربيه)"
)

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_ALL_WS_RE = re.compile(r"\s+")
_CHAR_FOLD_TABLE = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ک": "ك",
        "ی": "ي",
        "ہ": "ه",
        "\u2018": "'",
        "\u2019": "'",
    }
)


def is_arabic_locale(locale: str) -> bool:
    """Return whether a locale uses the Arabic language subtag."""
    normalized = locale.strip().lower()
    return normalized == "ar" or normalized.startswith(("ar-", "ar_"))


def _bound_text_head_tail(text: str, *, max_chars: int) -> str:
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]}\n{text[-(max_chars - half) :]}"


def strip_invisible_and_nfkc(text: str, *, max_chars: int = 32_000) -> str:
    """Bound text, normalize it with NFKC, and remove Unicode invisibles."""
    bounded = _bound_text_head_tail(text, max_chars=max_chars)
    normalized = unicodedata.normalize("NFKC", bounded)
    return "".join(
        ch
        for ch in normalized
        if unicodedata.category(ch) != "Cf"
        and ch not in {"\u034f", "\u180e"}
        and not "\ufe00" <= ch <= "\ufe0f"
    )


def fold_text_for_matching(text: str) -> str:
    """Normalize English and Arabic text for case-insensitive matching."""
    cleaned = strip_invisible_and_nfkc(text, max_chars=max(1, len(text)))
    cleaned = _ARABIC_DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.translate(_CHAR_FOLD_TABLE).lower()
    return _ALL_WS_RE.sub(" ", cleaned).strip()


def resolve_expected_language(
    agent_config: AgentConfig | None,
    *,
    fallback_language: Literal["en", "ar"],
) -> Literal["en", "ar"]:
    """Resolve explicit EN/AR-only locks, deferring bilingual rules to fallback."""
    if agent_config is None:
        return fallback_language
    raw = agent_config.instructions.language_constraints
    if not raw or not raw.strip():
        return fallback_language

    bounded = _bound_text_head_tail(raw, max_chars=4_000)
    normalized = fold_text_for_matching(bounded)
    if _BILINGUAL_CONSTRAINT_RE.search(normalized):
        return fallback_language
    en_only = bool(_EN_ONLY_CONSTRAINT_RE.search(normalized))
    ar_only = bool(_AR_ONLY_CONSTRAINT_RE.search(normalized))
    if en_only and not ar_only:
        return "en"
    if ar_only and not en_only:
        return "ar"
    return fallback_language


class GuardrailAction(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"


class GuardrailStage(StrEnum):
    INPUT = "input"
    OUTPUT = "output"


class GuardrailCategory(StrEnum):
    PROMPT_INJECTION = "prompt_injection"
    OUTPUT_LANGUAGE = "output_language"
    FORBIDDEN_CONTENT = "forbidden_content"


class GuardrailViolation(BaseModel, frozen=True):
    category: GuardrailCategory
    rule_id: _NonEmptyStr
    reason: _NonEmptyStr


class GuardrailResult(BaseModel, frozen=True):
    stage: GuardrailStage
    action: GuardrailAction
    violations: tuple[GuardrailViolation, ...] = ()

    @model_validator(mode="after")
    def _validate_action_and_violations(self) -> GuardrailResult:
        if self.action is GuardrailAction.BLOCK and not self.violations:
            raise ValueError("blocked guardrail results require at least one violation")
        if self.action is GuardrailAction.ALLOW and self.violations:
            raise ValueError("allowed guardrail results cannot contain violations")
        return self

    @property
    def blocked(self) -> bool:
        return self.action is GuardrailAction.BLOCK

    @classmethod
    def allow(cls, stage: GuardrailStage) -> GuardrailResult:
        return cls(stage=stage, action=GuardrailAction.ALLOW)

    @classmethod
    def block(
        cls, stage: GuardrailStage, violations: Sequence[GuardrailViolation]
    ) -> GuardrailResult:
        return cls(stage=stage, action=GuardrailAction.BLOCK, violations=tuple(violations))


class GuardrailInputContext(BaseModel, frozen=True):
    workspace_id: _NonEmptyStr
    agent_id: _NonEmptyStr
    sub_agent_id: _NonEmptyStr = DEFAULT_SUB_AGENT_ID
    channel: str = ""
    locale: _NonEmptyStr = "en"
    agent_config: AgentConfig | None = None


class GuardrailOutputContext(BaseModel, frozen=True):
    workspace_id: _NonEmptyStr
    agent_id: _NonEmptyStr
    sub_agent_id: _NonEmptyStr = DEFAULT_SUB_AGENT_ID
    channel: str = ""
    locale: _NonEmptyStr = "en"
    expected_language: Literal["en", "ar"] | None = None
    agent_config: AgentConfig | None = None
    is_platform_template: bool = False
    retrieved_context_present: bool = False


__all__ = [
    "GuardrailAction",
    "GuardrailCategory",
    "GuardrailInputContext",
    "GuardrailOutputContext",
    "GuardrailResult",
    "GuardrailStage",
    "GuardrailViolation",
    "fold_text_for_matching",
    "is_arabic_locale",
    "resolve_expected_language",
    "strip_invisible_and_nfkc",
]
