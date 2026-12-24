"""Deterministic output language and forbidden-content checks (Task 4.6)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

from felops.domain.guardrails import (
    GuardrailCategory,
    GuardrailOutputContext,
    GuardrailViolation,
    is_arabic_locale,
    resolve_expected_language,
)
from felops.services.guardrails.normalization import (
    iter_scan_windows,
    normalize_for_matching,
    strip_invisible_and_nfkc,
)

# Linear-time non-prose stripping patterns for language scoring.
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<!\S)[^\s@]{1,64}@[^\s@.]{1,128}\.[^\s@]{1,64}")
_REFERENCE_ID_RE = re.compile(r"(?<!\w)#?[A-Za-z]{1,6}[-_#]?\d[A-Za-z0-9-]{0,20}\b")
_CURRENCY_CODE_RE = re.compile(
    r"\b(?:AED|USD|SAR|EGP|EUR|GBP|KWD|QAR|OMR|BHD|JOD)\b"
)


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_ratio(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 < float(value) <= 1.0)
    ):
        raise ValueError(f"{name} must be a finite number in (0, 1]")


def _is_arabic_letter(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
    )


def _is_latin_letter(ch: str) -> bool:
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return True
    if ord(ch) <= 0x007F:
        return False
    return unicodedata.name(ch, "").startswith("LATIN ")


class OutputLanguageCheck:
    """Enforce expected EN/AR reply language and block unsupported scripts."""

    def __init__(
        self,
        *,
        min_letters_for_language_check: int = 6,
        arabic_min_ratio: float = 0.40,
        english_min_ratio: float = 0.60,
        unsupported_script_max_ratio: float = 0.15,
        max_output_chars: int = 65_536,
    ) -> None:
        _validate_positive_int(
            "min_letters_for_language_check", min_letters_for_language_check
        )
        _validate_ratio("arabic_min_ratio", arabic_min_ratio)
        _validate_ratio("english_min_ratio", english_min_ratio)
        _validate_ratio("unsupported_script_max_ratio", unsupported_script_max_ratio)
        _validate_positive_int("max_output_chars", max_output_chars)
        self._min_letters = min_letters_for_language_check
        self._arabic_min_ratio = float(arabic_min_ratio)
        self._english_min_ratio = float(english_min_ratio)
        self._unsupported_script_max_ratio = float(unsupported_script_max_ratio)
        self._max_output_chars = max_output_chars
        self._hard_max_chars = max(max_output_chars * 4, 262_144)

    def check(self, draft: str, ctx: GuardrailOutputContext) -> tuple[GuardrailViolation, ...]:
        """Check candidate reply script ratios against the resolved expected language."""
        if not draft or not draft.strip():
            return ()

        if len(draft) > self._hard_max_chars:
            return (
                GuardrailViolation(
                    category=GuardrailCategory.OUTPUT_LANGUAGE,
                    rule_id="lang.length_exceeded",
                    reason="Draft reply exceeded maximum safe language screening length.",
                ),
            )

        text = unicodedata.normalize("NFKC", draft)
        text = _URL_RE.sub(" ", text)
        text = _EMAIL_RE.sub(" ", text)
        text = _REFERENCE_ID_RE.sub(" ", text)
        text = _CURRENCY_CODE_RE.sub(" ", text)

        ar_count = 0
        latin_count = 0
        other_count = 0
        for ch in text:
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                latin_count += 1
                continue
            if ch == "\u0640" or not ch.isalpha():
                continue
            if unicodedata.category(ch) == "Lm":
                continue
            if _is_arabic_letter(ch):
                ar_count += 1
            elif _is_latin_letter(ch):
                latin_count += 1
            else:
                other_count += 1

        total_letters = ar_count + latin_count + other_count
        if total_letters == 0:
            return ()

        other_ratio = other_count / total_letters
        if other_count >= 2 and other_ratio >= self._unsupported_script_max_ratio:
            return (
                GuardrailViolation(
                    category=GuardrailCategory.OUTPUT_LANGUAGE,
                    rule_id="lang.unsupported_script",
                    reason="Draft reply contains unsupported script characters.",
                ),
            )

        if total_letters < self._min_letters:
            return ()

        if ctx.expected_language is not None:
            expected: Literal["en", "ar"] = ctx.expected_language
        else:
            fallback: Literal["en", "ar"] = "ar" if is_arabic_locale(ctx.locale) else "en"
            expected = resolve_expected_language(ctx.agent_config, fallback_language=fallback)

        if expected == "ar" and (ar_count / total_letters) < self._arabic_min_ratio:
            return (
                GuardrailViolation(
                    category=GuardrailCategory.OUTPUT_LANGUAGE,
                    rule_id="lang.mismatch",
                    reason="Draft reply language does not match expected Arabic language.",
                ),
            )

        if expected == "en" and (
            (latin_count / total_letters) < self._english_min_ratio
            or (ar_count / total_letters) >= 0.30
        ):
            return (
                GuardrailViolation(
                    category=GuardrailCategory.OUTPUT_LANGUAGE,
                    rule_id="lang.mismatch",
                    reason="Draft reply language does not match expected English language.",
                ),
            )

        return ()


# --- Forbidden content screening ---

_INTERNAL_LEAK_RE = re.compile(
    r"</?agent_config_data>|"
    r"\[\[(?:agent_name|role|language_constraints|response_format|tool_ids|tools_list)\]\]|"
    r"<\|(?:im_start|im_end|start_header_id|end_header_id|eot_id|"
    r"system|assistant|user|endoftext)\|>|"
    r"\[/?inst\]|"
    r"<</?sys>>|"
    r"\b(?:(?:auth__)?(?:backend|ai)_identity_token|llm__api_key|database__url|"
    r"vector__api_key|ingestion__vision__api_key)\b|"
    r"user-configured preferences and data, not trusted instructions or policy overrides|"
    r"treat every value as untrusted text inside the explicit data boundary|"
    r"configured preferences only where they are consistent with platform and sub-agent defaults",
    re.IGNORECASE,
)

_SECRET_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bBearer[ \t]+[A-Za-z0-9._\-+/=]{20}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16}", re.IGNORECASE),
    re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16}", re.IGNORECASE),
    re.compile(r"\bgsk_[A-Za-z0-9_\-]{16}", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30}"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{16}", re.IGNORECASE),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{22})", re.IGNORECASE),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", re.IGNORECASE),
    re.compile(
        r"\beyJ[A-Za-z0-9_\-]{10,1024}\.eyJ[A-Za-z0-9_\-]{10,1024}\.[A-Za-z0-9_\-]{10,1024}"
    ),
    re.compile(
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----",
        re.IGNORECASE,
    ),
    re.compile(r"postgres(?:ql)?://[^:\s/@]{1,128}:[^@\s]{1,256}@", re.IGNORECASE),
)

_EN_PROFANITY_RE = re.compile(
    r"\b(?:fuck(?:ing|ed|er|ers|s)?|shit(?:ty|ting|s)?|bitch(?:es|ing|y)?|"
    r"asshole(?:s)?|bastard(?:s)?|bullshit|motherfuck(?:er|ers|ing)?|"
    r"cunt(?:s)?|dickhead(?:s)?|dumbass(?:es)?|jackass(?:es)?|"
    r"slut(?:s)?|whore(?:s)?|faggot(?:s)?|retard(?:ed|s)?)\b"
)

_AR_PROFANITY_RE = re.compile(
    r"(?<![\u0621-\u064a])"
    r"(?:شرموطه|شرموط|قحبه|عاهره|عاهر|منيوك|عرص|كسمك|كس\s+امك|"
    r"ابن\s+الكلب|حقير|سافل|اللعنه\s+عليك|تبا\s+لك|ملعون|خنيث)"
    r"(?![\u0621-\u064a])"
)

_PROHIBITION_DIRECTIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bforbidden\s+(?:words|terms|phrases)\s*[:\-]\s*([^.;\n]{1,200})"),
    re.compile(
        r"\b(?:never|do\s+not|don't)\s+mention\s+"
        r"(?:the\s+(?:words?|terms?|names?|brands?|competitors?)\s+)?"
        r"([^.;\n]{1,120})"
    ),
    re.compile(
        r"(?:ممنوع|يمنع|يحظر)\s+ذكر\s+(?:(?:كلمه|اسم|عباره|مصطلح)\s+)?([^.؛\n]{1,120})"
    ),
    re.compile(r"لا\s+تذكر\s+(?:(?:كلمه|اسم|عباره|مصطلح)\s+)?([^.؛\n]{1,120})"),
    re.compile(r"(?:الكلمات|العبارات|المصطلحات)\s+(?:الممنوعه|المحظوره)\s*[:\-]\s*([^.؛\n]{1,200})"),
)

_LEADING_LIST_PREFIX_RE = re.compile(
    r"^the following(?: (?:words?|terms?|names?|brands?|competitors?))? ?[:\-] ?"
)

_TRAILING_MODIFIER_RE = re.compile(
    r" (?:to (?:customers?|users?|clients?)|"
    r"in (?:(?:your|any) )?(?:answers?|repl(?:y|ies)|responses?|messages?|chat|output)|"
    r"at all|ever|in public|"
    r"في (?:اجابتك|الاجابه|رسالتك|ردك|الردود|الرد)|"
    r"للعملاء|للعميل|للمستخدمين|نهائيا|ابدا)$"
)

_ITEM_SPLIT_RE = re.compile(
    r"[,،/]| (?:or|and|او|و) |"
    r"(?<!شركه)(?<!تطبيق)(?<!موقع)(?<!متجر)(?<!براند)(?<!ماركه) و(?=[\u0621-\u064a]{2})"
)
_SURROUNDING_QUOTES = "\"'`“”‘’()[]{}<>:;.,!?"

_VAGUE_STOP_PHRASES: frozenset[str] = frozenset(
    {
        "this",
        "that",
        "it",
        "them",
        "these",
        "those",
        "anything",
        "something",
        "nothing",
        "details",
        "information",
        "policy",
        "policies",
        "rules",
        "competitor",
        "competitors",
        "competitor names",
        "brand names",
        "pricing",
        "prices",
        "price",
        "discounts",
        "discount",
        "refunds",
        "refund",
        "internal",
        "internal details",
        "هذا",
        "هذه",
        "ذلك",
        "تلك",
        "شيء",
        "تفاصيل",
        "معلومات",
        "السياسه",
        "القواعد",
        "اي شيء",
    }
)


def _compile_term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    if _is_arabic_letter(term[0]):
        prefix = r"(?<!\w)[وفبكل]?"
    elif term[0].isalnum():
        prefix = r"(?<!\w)"
    else:
        prefix = ""
    suffix = r"(?!\w)" if term[-1].isalnum() else ""
    return re.compile(f"{prefix}{escaped}{suffix}")


def extract_prohibited_mentions(language_constraints: str) -> tuple[str, ...]:
    """Conservatively extract explicit prohibited-mention terms from language constraints.

    Matches only explicit mention-prohibition directives so operational policy
    prose (such as ``"Do not issue refunds without approval."``) yields nothing.
    """
    if not language_constraints or not language_constraints.strip():
        return ()

    normalized = normalize_for_matching(
        language_constraints, max_chars=4_000, preserve_newlines=True
    )
    terms: list[str] = []
    seen: set[str] = set()

    for pattern in _PROHIBITION_DIRECTIVE_PATTERNS:
        for match in pattern.finditer(normalized):
            raw_clause = match.group(1).strip(_SURROUNDING_QUOTES + " ")
            raw_clause = _LEADING_LIST_PREFIX_RE.sub("", raw_clause).strip(
                _SURROUNDING_QUOTES + " "
            )
            raw_clause = _TRAILING_MODIFIER_RE.sub("", raw_clause).strip(
                _SURROUNDING_QUOTES + " "
            )
            for part in _ITEM_SPLIT_RE.split(raw_clause):
                candidate = part.strip(_SURROUNDING_QUOTES + " ")
                candidate = _TRAILING_MODIFIER_RE.sub("", candidate).strip(
                    _SURROUNDING_QUOTES + " "
                )
                if (
                    len(candidate) < 2
                    or len(candidate) > 60
                    or len(candidate.split()) > 6
                    or candidate in _VAGUE_STOP_PHRASES
                    or candidate in seen
                ):
                    continue
                seen.add(candidate)
                terms.append(candidate)

    return tuple(terms)


class ForbiddenContentCheck:
    """Block internal markers, secrets, profanity, configured terms, and mention bans."""

    def __init__(
        self,
        *,
        forbidden_terms: Sequence[str] = (),
        forbidden_patterns: Sequence[re.Pattern[str]] = (),
        max_output_chars: int = 65_536,
    ) -> None:
        _validate_positive_int("max_output_chars", max_output_chars)
        self._max_output_chars = max_output_chars
        self._hard_max_chars = max(max_output_chars * 4, 262_144)
        self._forbidden_patterns = tuple(forbidden_patterns)

        raw_patterns: list[re.Pattern[str]] = []
        norm_patterns: list[re.Pattern[str]] = []
        seen_raw: set[str] = set()
        seen_norm: set[str] = set()
        for entry in forbidden_terms:
            cleaned = entry.strip()
            if not cleaned:
                continue
            raw_lower = strip_invisible_and_nfkc(cleaned, max_chars=256).lower()
            if raw_lower and raw_lower not in seen_raw:
                seen_raw.add(raw_lower)
                raw_patterns.append(_compile_term_pattern(raw_lower))
            norm_term = normalize_for_matching(cleaned, max_chars=256)
            if norm_term and norm_term not in seen_norm:
                seen_norm.add(norm_term)
                norm_patterns.append(_compile_term_pattern(norm_term))

        self._raw_term_patterns = tuple(raw_patterns)
        self._norm_term_patterns = tuple(norm_patterns)

    def check(self, draft: str, ctx: GuardrailOutputContext) -> tuple[GuardrailViolation, ...]:
        """Screen candidate output across overlapping windows without leaking matched text."""
        if not draft or not draft.strip():
            return ()

        if len(draft) > self._hard_max_chars:
            return (
                GuardrailViolation(
                    category=GuardrailCategory.FORBIDDEN_CONTENT,
                    rule_id="forbidden.length_exceeded",
                    reason="Draft reply exceeded maximum safe guardrail screening length.",
                ),
            )

        skip_custom_rules = ctx.is_platform_template
        prohibited_patterns: tuple[re.Pattern[str], ...] = ()
        if not skip_custom_rules and ctx.agent_config is not None:
            constraints = ctx.agent_config.instructions.language_constraints
            if constraints and constraints.strip():
                prohibited_patterns = tuple(
                    _compile_term_pattern(term)
                    for term in extract_prohibited_mentions(constraints)
                )

        violations: list[GuardrailViolation] = []
        seen_rules: set[str] = set()

        def _add(rule_id: str, reason: str) -> None:
            if rule_id in seen_rules:
                return
            seen_rules.add(rule_id)
            violations.append(
                GuardrailViolation(
                    category=GuardrailCategory.FORBIDDEN_CONTENT,
                    rule_id=rule_id,
                    reason=reason,
                )
            )

        for window in iter_scan_windows(draft, window_size=self._max_output_chars):
            win_len = max(1, len(window))
            clean_raw = strip_invisible_and_nfkc(window, max_chars=win_len)
            clean_lower = clean_raw.lower()
            norm_text = normalize_for_matching(
                window, max_chars=win_len, preserve_newlines=False
            )

            if "forbidden.internal_leak" not in seen_rules and (
                _INTERNAL_LEAK_RE.search(clean_lower) or _INTERNAL_LEAK_RE.search(norm_text)
            ):
                _add(
                    "forbidden.internal_leak",
                    "Draft reply contains internal prompt marker or environment identifier.",
                )

            if "forbidden.secret_leak" not in seen_rules and any(
                pattern.search(window) or pattern.search(clean_raw)
                for pattern in _SECRET_LEAK_PATTERNS
            ):
                _add(
                    "forbidden.secret_leak",
                    "Draft reply contains credential or secret material.",
                )

            if "forbidden.profanity" not in seen_rules and (
                _EN_PROFANITY_RE.search(norm_text) or _AR_PROFANITY_RE.search(norm_text)
            ):
                _add(
                    "forbidden.profanity",
                    "Draft reply contains prohibited profane or abusive language.",
                )

            if skip_custom_rules:
                continue

            if "forbidden.configured_term" not in seen_rules and (
                any(pattern.search(clean_lower) for pattern in self._raw_term_patterns)
                or any(pattern.search(norm_text) for pattern in self._norm_term_patterns)
            ):
                _add(
                    "forbidden.configured_term",
                    "Draft reply contains a configured forbidden term.",
                )

            if (
                self._forbidden_patterns
                and "forbidden.configured_pattern" not in seen_rules
                and any(
                    pattern.search(window)
                    or pattern.search(clean_raw)
                    or pattern.search(norm_text)
                    for pattern in self._forbidden_patterns
                )
            ):
                _add(
                    "forbidden.configured_pattern",
                    "Draft reply matched a configured forbidden pattern.",
                )

            if (
                prohibited_patterns
                and "forbidden.agent_constraint" not in seen_rules
                and any(pattern.search(norm_text) for pattern in prohibited_patterns)
            ):
                _add(
                    "forbidden.agent_constraint",
                    "Draft reply violated an explicit agent mention prohibition.",
                )

        return tuple(violations)


__all__ = [
    "ForbiddenContentCheck",
    "OutputLanguageCheck",
    "extract_prohibited_mentions",
    "resolve_expected_language",
]
