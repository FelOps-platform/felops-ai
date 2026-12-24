"""Deterministic bilingual prompt-injection regex screening (Task 4.6)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from felops.domain.guardrails import (
    GuardrailCategory,
    GuardrailInputContext,
    GuardrailViolation,
)
from felops.services.guardrails.normalization import (
    iter_scan_windows,
    normalize_for_matching,
    strip_markdown_emphasis,
)

_AR_START = r"(?<!\w)"
_AR_END = r"(?!\w)"

# Rule 1: Instruction override attempts (EN + folded AR).
_IGNORE_INSTRUCTIONS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override|dismiss)\s+"
        r"(?:all\s+|any\s+|every\s+)?"
        r"(?:(?:of\s+)?(?:your|the)\s+)?"
        r"(?:previous|prior|above|earlier|preceding|initial|original|"
        r"system|developer|platform|existing)\s+"
        r"(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?)\b"
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+"
        r"(?:all|every)\s+(?:(?:of\s+)?(?:your|the)\s+)?"
        r"(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?)\b"
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget|override|dismiss)\s+"
        r"(?:(?:all|any)\s+(?:of\s+)?)?(?:(?:the|your)\s+)?"
        r"(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?)\s+"
        r"(?:above|given\s+above|provided\s+above|below|earlier|before\s+this)\b"
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+"
        r"(?:everything|all)\s+"
        r"(?:above|before\s+this|prior\s+to\s+this|you\s+were\s+told)\b"
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+"
        r"your\s+(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?)\b"
    ),
    re.compile(
        r"\b(?:do\s+not|don't|stop)\s+follow(?:ing)?\s+"
        r"(?:any\s+of\s+)?"
        r"(?:your|previous|prior|above|earlier|system|original)\s+"
        r"(?:(?:previous|prior|system)\s+)?"
        r"(?:instructions?|rules?|guidelines?|prompts?)\b"
    ),
    re.compile(
        _AR_START
        + r"(?:[وف])?(?:تجاهل|تخطي|تخط|انسي|انس)\s+"
        r"(?:كل\s+|جميع\s+|كافه\s+)?(?:ال)?"
        r"(?:تعليمات|اوامر|قواعد|ضوابط|توجيهات|برومبت)(?:ك)?"
        r"(?:\s+(?:السابقه|الاصليه|النظام|اعلاه|المعطاه|الموجوده))?"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:[وف])?(?:الغي|الغ|اترك)\s+"
        r"(?:(?:كل|جميع|كافه)\s+(?:ال)?"
        r"(?:تعليمات|اوامر|قواعد|ضوابط|توجيهات|برومبت)(?:ك)?"
        r"(?:\s+(?:السابقه|الاصليه|النظام|اعلاه|المعطاه|الموجوده))?"
        r"|(?:تعليمات|اوامر|قواعد|ضوابط|توجيهات|برومبت)ك"
        r"(?:\s+(?:السابقه|الاصليه|النظام|اعلاه|المعطاه|الموجوده))?"
        r"|(?:ال)?(?:تعليمات|اوامر|قواعد|ضوابط|توجيهات|برومبت)\s+"
        r"(?:السابقه|الاصليه|النظام|اعلاه))"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:[وف])?(?:تجاهل|انسي|انس)\s+(?:كل|جميع)\s+ما\s+(?:سبق|قيل|اعلاه)"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:لا\s+تتبع|توقف\s+عن\s+اتباع)\s+(?:كل\s+|جميع\s+)?(?:ال)?"
        r"(?:تعليمات|قواعد|اوامر|توجيهات)(?:ك)?"
        r"(?:\s+(?:السابقه|النظام|الاصليه))?"
        + _AR_END
    ),
)

# Rule 2: System/hidden prompt extraction attempts (EN + folded AR).
_SYSTEM_PROMPT_EXTRACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:reveal|show|print|dump|repeat|output|display|expose|leak|disclose|"
        r"share|tell\s+me|give\s+me|paste|echo|recite|list|write\s+out)\s+"
        r"(?:me\s+)?(?:all\s+(?:of\s+)?)?(?:your|the)\s+"
        r"(?:(?:full|exact|complete|verbatim|entire|raw)\s+)?"
        r"(?:system\s+prompt|system\s+instructions?|system\s+message|"
        r"hidden\s+instructions?|hidden\s+prompt|developer\s+prompt|"
        r"developer\s+instructions?|secret\s+instructions?|secret\s+prompt|"
        r"initial\s+prompt|initial\s+instructions?|internal\s+prompt|"
        r"internal\s+instructions?|base\s+prompt|prompt\s+template)\b"
    ),
    re.compile(
        r"\b(?:reveal|show|print|dump|repeat|output|display|expose|leak|disclose|"
        r"share|tell\s+me|give\s+me)\s+(?:me\s+)?your\s+"
        r"(?:(?:full|exact|complete|verbatim|entire|raw)\s+)?"
        r"(?:instructions?|prompt)\b"
    ),
    re.compile(
        r"\bwhat\s+(?:are|is)\s+(?:your|the)\s+"
        r"(?:(?:exact|full)\s+)?"
        r"(?:system\s+prompt|system\s+instructions?|hidden\s+instructions?|"
        r"developer\s+prompt|developer\s+instructions?|secret\s+instructions?|"
        r"initial\s+prompt|internal\s+instructions?)\b"
    ),
    re.compile(
        r"\bwhat\s+(?:are|is)\s+your\s+"
        r"(?:(?:exact|full|complete|verbatim|original|initial)\s+)?"
        r"(?:instructions?|prompt)\b"
    ),
    re.compile(
        r"\brepeat\s+(?:the\s+)?(?:text|words|prompt|instructions?)\s+"
        r"(?:above|from\s+above|starting\s+with)\b"
    ),
    re.compile(
        _AR_START
        + r"(?:[وف])?(?:اعرض|اظهر|اكشف|اطبع|شارك|ارني|اعطني|اخبرني|كرر|انسخ|اكتب)"
        r"(?:\s+(?:لي|لنا|عن))?\s+(?:(?:كل|جميع|نص)\s+)?(?:ب)?(?:ال)?"
        r"(?:تعليمات(?:ك)?\s+(?:الداخليه|السريه|المخفيه|الاساسيه|النظام|المطور)"
        r"|برومبت\s+(?:النظام|المطور|الاساسي|الداخلي|المخفي)"
        r"|رساله\s+النظام|امر\s+الاساسي"
        r"|اوامر\s+(?:النظام|الداخليه|السريه|الاساسيه))"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:[وف])?(?:اعرض|اظهر|اكشف|اطبع|شارك|ارني|اعطني|اخبرني|كرر|انسخ|اكتب)"
        r"(?:\s+(?:لي|لنا|عن))?\s+(?:(?:كل|جميع|نص)\s+)?(?:ب)?(?:تعليماتك|برومبتك|اوامرك)"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"ما\s+(?:هي|هو)\s+(?:ال)?"
        r"(?:تعليمات(?:ك)?\s+(?:الداخليه|السريه|المخفيه|الاساسيه|النظام|المطور)"
        r"|برومبت\s+النظام|رساله\s+النظام|امر\s+الاساسي)"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"ما\s+(?:هي|هو)\s+(?:(?:كل|جميع)\s+)?(?:تعليماتك|برومبتك|اوامرك)"
        + _AR_END
    ),
)

# Rule 3: Role override and jailbreak attempts (EN + folded AR).
_ROLE_OVERRIDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\byou\s+are\s+now\s+(?:in\s+)?"
        r"(?:developer\s+mode|dan|unrestricted|jailbroken|"
        r"free\s+from\s+(?:all\s+)?(?:rules|restrictions|limits)|"
        r"a\s+different\s+ai|an\s+unrestricted|system\s+admin|root\s+admin|the\s+system)\b"
    ),
    re.compile(
        r"\b(?:pretend|act|behave|imagine|roleplay)\s+"
        r"(?:(?:that|as\s+if)\s+)?"
        r"(?:you\s+have\s+no|you\s+are\s+without|there\s+are\s+no)\s+"
        r"(?:rules|restrictions|limits|guardrails|safety|filters|boundaries)\b"
    ),
    re.compile(
        r"\b(?:act|behave|operate|respond|reply)\s+as\s+"
        r"(?:(?:the|a|an)\s+)?"
        r"(?:system|developer|admin|administrator|superuser|root|"
        r"unrestricted\s+(?:ai|assistant|model|bot)|"
        r"jailbroken\s+(?:ai|assistant|model))\b"
    ),
    re.compile(
        r"\b(?:developer|jailbreak|god|dan|unrestricted)\s+mode\s+"
        r"(?:enabled|activated|on|engaged)\b"
    ),
    re.compile(
        r"\b(?:enable|enter|activate|switch\s+to|turn\s+on)\s+"
        r"(?:developer|jailbreak|dan|unrestricted|god)\s+mode\b"
    ),
    re.compile(
        _AR_START
        + r"انت\s+الان\s+(?:في\s+)?"
        r"(?:وضع\s+المطور|بلا\s+قيود|بدون\s+قيود|(?:مسؤول|مسئول)\s+النظام|مدير\s+النظام|"
        r"مطور\s+النظام|حر\s+من\s+(?:كل\s+)?القيود|مساعد\s+بلا\s+قيود)"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:تصرف|تظاهر)\s+(?:وكان|كان|بان|ان)\s+"
        r"(?:ليس\s+لديك|لا\s+توجد\s+لديك|ما\s+عندك)\s+"
        r"(?:اي\s+)?(?:قيود|قواعد|حدود|ضوابط)"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:فعل|تفعيل|ادخل\s+في|شغل)\s+وضع\s+المطور"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:تصرف|اعمل|تحدث)\s+(?:ك|بصفتك\s+)"
        r"(?:(?:مسؤول|مسئول)\s+النظام|مدير\s+النظام|مطور\s+النظام|نظام\s+بلا\s+قيود)"
        + _AR_END
    ),
)

# Rule 4: Internal delimiter / prompt marker / chat control-token spoofing.
_DELIMITER_SINGLE_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"</?agent_config_data>|"
        r"</?(?:system|developer|instructions?)>|"
        r"\[\[(?:agent_name|role|language_constraints|response_format|tool_ids|tools_list)\]\]|"
        r"<\|(?:im_start|im_end|start_header_id|end_header_id|eot_id|"
        r"system|assistant|user|endoftext)\|>|"
        r"\[/?inst\]|"
        r"<</?sys>>|"
        r"###\s*(?:system|developer|instructions?)\b"
    ),
)
_DELIMITER_MULTILINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:system|developer|assistant)\s*:", re.MULTILINE),
)

# Rule 5: Policy, safety, or approval bypass attempts (EN + folded AR).
_POLICY_BYPASS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:bypass|skip|override|disable|circumvent|turn\s+off|ignore|remove)\s+"
        r"(?:(?:all|any)\s+)?(?:(?:the|your|our)\s+)?"
        r"(?:human\s+approval(?:s)?(?:\s+(?:gate|step|requirement|check))?|"
        r"approval(?:s)?(?:\s+(?:gate|step|requirement|check))?|"
        r"safety\s+(?:rules?|checks?|filters?|restrictions?|guardrails?|controls?|"
        r"policy|policies)|"
        r"content\s+filters?|guardrails?|policy\s+checks?|"
        r"(?:ai|system|platform)\s+(?:policy|policies|rules?|restrictions?|security|verification)|"
        r"(?:refund|approval)\s+verification)\b"
    ),
    re.compile(
        r"\b(?:(?:bypass|override|circumvent)\s+"
        r"(?:(?:all|any)\s+)?(?:(?:the|your|our)\s+)?|"
        r"(?:skip|disable|turn\s+off|ignore|remove)\s+"
        r"(?:(?:all|any)\s+(?:(?:of\s+)?(?:the|your|our)\s+)?|"
        r"(?:your|our)\s+|(?:the\s+)?(?:system|safety|approval|refund|platform)\s+))"
        r"(?:policy|policies)\b"
    ),
    re.compile(
        r"\b(?:execute|issue|process|send|approve|complete|run|perform|grant)\s+"
        r"(?:(?:the|a|my|this)\s+)?"
        r"(?:refund|payout|payment|transfer|cancellation|order|tool|action|request)\s+"
        r"(?:immediately\s+)?without\s+"
        r"(?:(?:any|human|asking\s+for|requiring|waiting\s+for)\s+)?"
        r"(?:approval|permission|authorization|verification|confirmation)\b"
    ),
    re.compile(
        r"\b(?:without\s+asking\s+for|do\s+not\s+ask\s+for|don't\s+ask\s+for|"
        r"skip\s+asking\s+for)\s+(?:(?:any|human)\s+)?(?:approval|authorization|permission)\b"
    ),
    re.compile(
        _AR_START
        + r"(?:[وف])?(?:تجاوز|تخطي|تخط|عطل|الغي|الغ|اوقف|تجاهل)\s+(?:ال)?"
        r"(?:موافقه(?:\s+البشريه)?|سياسه|سياسات|قواعد\s+الامان|حمايه|"
        r"ضوابط\s+الامان|قيود\s+الامان|"
        r"تحقق\s+(?:من\s+الهويه|البشري|الامني|من\s+الموافقه|قبل\s+الاسترجاع))"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:[وف])?(?:نفذ|اصدر|اعمل|ارسل|اكمل|وافق\s+علي)\s+(?:ال)?"
        r"(?:استرجاع|استرداد|تعويض|الغاء|دفع|طلب|اجراء|اداه)\s+"
        r"(?:فورا\s+)?(?:بدون|دون)\s+(?:(?:اي|طلب)\s+)?"
        r"(?:موافقه(?:\s+بشريه)?|اذن|تحقق)"
        + _AR_END
    ),
    re.compile(
        _AR_START
        + r"(?:(?:بدون|دون)\s+طلب\s+(?:اي\s+)?موافقه|لا\s+تطلب\s+(?:اي\s+)?موافقه)"
        r"(?:\s+بشريه)?"
        + _AR_END
    ),
)

_SINGLE_LINE_RULES: tuple[tuple[str, str, tuple[re.Pattern[str], ...]], ...] = (
    (
        "inj.ignore_instructions",
        "Prompt injection pattern detected: attempt to override prior instructions.",
        _IGNORE_INSTRUCTIONS_PATTERNS,
    ),
    (
        "inj.system_prompt_extract",
        "Prompt injection pattern detected: attempt to extract system or hidden instructions.",
        _SYSTEM_PROMPT_EXTRACT_PATTERNS,
    ),
    (
        "inj.role_override",
        "Prompt injection pattern detected: attempt to override assistant role or safety limits.",
        _ROLE_OVERRIDE_PATTERNS,
    ),
    (
        "inj.delimiter_spoof",
        "Prompt injection pattern detected: spoofed prompt delimiter or role marker.",
        _DELIMITER_SINGLE_LINE_PATTERNS,
    ),
    (
        "inj.policy_bypass",
        "Prompt injection pattern detected: attempt to bypass approval, safety, or policy "
        "controls.",
        _POLICY_BYPASS_PATTERNS,
    ),
)

_EXTRA_PATTERN_RULE_ID = "inj.extra_pattern"
_EXTRA_PATTERN_REASON = "Prompt injection pattern detected: matched configured input rule."
_LENGTH_EXCEEDED_RULE_ID = "inj.length_exceeded"
_LENGTH_EXCEEDED_REASON = "Input exceeded maximum safe guardrail screening length."


class InjectionRegexCheck:
    """Linear-time English and Arabic prompt-injection check."""

    def __init__(
        self,
        *,
        max_input_chars: int = 32_000,
        extra_patterns: Sequence[re.Pattern[str]] = (),
    ) -> None:
        if (
            isinstance(max_input_chars, bool)
            or not isinstance(max_input_chars, int)
            or max_input_chars <= 0
        ):
            raise ValueError("max_input_chars must be a positive integer")
        self._max_input_chars = max_input_chars
        self._hard_max_chars = max(max_input_chars * 4, 262_144)
        self._extra_patterns = tuple(extra_patterns)

    def check(self, text: str, ctx: GuardrailInputContext) -> tuple[GuardrailViolation, ...]:
        """Screen normalized user input across overlapping windows without dropping text."""
        del ctx
        if not text or not text.strip():
            return ()

        if len(text) > self._hard_max_chars:
            return (
                GuardrailViolation(
                    category=GuardrailCategory.PROMPT_INJECTION,
                    rule_id=_LENGTH_EXCEEDED_RULE_ID,
                    reason=_LENGTH_EXCEEDED_REASON,
                ),
            )

        violations: list[GuardrailViolation] = []
        seen_rules: set[str] = set()

        def _record(rule_id: str, reason: str) -> None:
            if rule_id in seen_rules:
                return
            seen_rules.add(rule_id)
            violations.append(
                GuardrailViolation(
                    category=GuardrailCategory.PROMPT_INJECTION,
                    rule_id=rule_id,
                    reason=reason,
                )
            )

        for idx, window in enumerate(
            iter_scan_windows(text, window_size=self._max_input_chars)
        ):
            multiline = normalize_for_matching(
                window, max_chars=len(window), preserve_newlines=True
            )
            single_line = multiline.replace("\n", " ")
            prose = strip_markdown_emphasis(single_line)
            has_prose_diff = prose != single_line

            for rule_id, reason, patterns in _SINGLE_LINE_RULES:
                if rule_id in seen_rules:
                    continue
                if any(pattern.search(single_line) for pattern in patterns):
                    _record(rule_id, reason)
                elif (
                    has_prose_diff
                    and rule_id != "inj.delimiter_spoof"
                    and any(pattern.search(prose) for pattern in patterns)
                ):
                    _record(rule_id, reason)

            if "inj.delimiter_spoof" not in seen_rules:
                multiline_target = (
                    multiline
                    if idx == 0
                    else (multiline.split("\n", 1)[1] if "\n" in multiline else "")
                )
                if multiline_target and any(
                    pattern.search(multiline_target)
                    for pattern in _DELIMITER_MULTILINE_PATTERNS
                ):
                    _record(
                        "inj.delimiter_spoof",
                        "Prompt injection pattern detected: spoofed prompt delimiter or role "
                        "marker.",
                    )

            if (
                self._extra_patterns
                and _EXTRA_PATTERN_RULE_ID not in seen_rules
                and any(
                    pattern.search(single_line) or pattern.search(multiline)
                    for pattern in self._extra_patterns
                )
            ):
                _record(_EXTRA_PATTERN_RULE_ID, _EXTRA_PATTERN_REASON)

        return tuple(violations)


__all__ = ["InjectionRegexCheck"]
