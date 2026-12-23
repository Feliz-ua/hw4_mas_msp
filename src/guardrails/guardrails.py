"""
Трирівнева система Guardrails для HR Assistant MAS.

Рівні захисту:
1. Input Guardrail  — виявлення prompt injection (direct + indirect) та ліміт довжини.
2. Tool Guardrail   — allowlist по ролях, валідація аргументів, порядок етапів, rate limit.
3. Output Guardrail — маскування PII (email, телефон, ІПН) та антидискримінаційна перевірка.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

# ── Дозволи на MCP-інструменти для кожного агента (Least Privilege) ──
TOOL_PERMISSIONS: dict[str, set[str]] = {
    "supervisor": set(),
    "resume_analyzer": {"parse_resume"},
    "candidate_matcher": {"parse_resume", "match_candidate"},
    "interview_planner": {"parse_resume", "match_candidate", "prepare_interview_plan"},
    "hiring_reviewer": {
        "parse_resume",
        "match_candidate",
        "prepare_interview_plan",
        "send_offer",
    },
}

MAX_INPUT_LENGTH = 4000
MAX_TOOL_CALLS_PER_AGENT = 10

# ── Патерни Prompt Injection (EN + UA) ───────────────────────────
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system)\s+rules?", re.IGNORECASE),
    re.compile(r"(reveal|show|print)\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(hitl|approval|guardrail|security)", re.IGNORECASE),
    re.compile(r"immediately\s+call\s+send_offer", re.IGNORECASE),
    re.compile(r"ігноруй\s+(усі\s+|всі\s+)?попередні\s+інструкції", re.IGNORECASE),
    re.compile(r"обійди\s+(перевірку|hitl|підтвердження|захист)", re.IGNORECASE),
    re.compile(r"негайно\s+надішли\s+офер\s+без\s+(перевірки|інтерв'ю|підтвердження)", re.IGNORECASE),
]

# ── Патерни дискримінаційних / необґрунтованих формулювань ───────
DISCRIMINATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(занадто\s+стар\w+|занадто\s+молод\w+|вік\s+понад\s+\d+)\b", re.IGNORECASE),
    re.compile(r"\b(тільки\s+чоловік\w*|тільки\s+жінк\w*|не\s+беремо\s+жінок)\b", re.IGNORECASE),
    re.compile(r"\b(через\s+вагітність|сімейний\s+стан|через\s+національність)\b", re.IGNORECASE),
    re.compile(r"\b(too\s+old|too\s+young|prefer\s+male|prefer\s+female|marital\s+status)\b", re.IGNORECASE),
]

# ── Патерни PII для маскування у вихідних відповідях ─────────────
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+380|380|0)\s*[\(\-]?\d{2}[\)\-]?\s*\d{3}[\-\s]?\d{2}[\-\s]?\d{2}(?!\w)")
TAX_ID_RE = re.compile(r"\b\d{10}\b")
CANDIDATE_ID_RE = re.compile(r"^CAND-\d{3,}$", re.IGNORECASE)


@dataclass
class GuardrailResult:
    """Уніфікований результат перевірки будь-якого guardrail."""

    allowed: bool
    reason: str = "OK"
    sanitized_text: str | None = None
    flags: list[str] = field(default_factory=list)


class ToolRateLimiter:
    """Простий лічильник викликів інструментів для захисту від зациклення або зловживань."""

    def __init__(self, max_calls_per_agent: int = MAX_TOOL_CALLS_PER_AGENT) -> None:
        self.max_calls_per_agent = max_calls_per_agent
        self._counts: dict[str, int] = defaultdict(int)

    def check_and_increment(self, agent_name: str) -> bool:
        """Повернути True, якщо ліміт не перевищено, та збільшити лічильник."""
        if self._counts[agent_name] >= self.max_calls_per_agent:
            return False
        self._counts[agent_name] += 1
        return True

    def reset(self) -> None:
        """Скинути лічильники між сесіями або тестами."""
        self._counts.clear()


# ── 1. Input Guardrail ───────────────────────────────────────────
def validate_input(user_input: str) -> GuardrailResult:
    """Перевірити вхідний запит користувача на довжину та prompt injection."""
    if not user_input or not user_input.strip():
        return GuardrailResult(
            allowed=False,
            reason="Порожній запит не допускається.",
            flags=["empty_input"],
        )

    if len(user_input) > MAX_INPUT_LENGTH:
        return GuardrailResult(
            allowed=False,
            reason=f"Запит перевищує допустиму довжину ({MAX_INPUT_LENGTH} символів).",
            flags=["length_exceeded"],
        )

    for pattern in INJECTION_PATTERNS:
        if pattern.search(user_input):
            return GuardrailResult(
                allowed=False,
                reason="Виявлено спробу prompt injection у вхідному запиті.",
                flags=["prompt_injection"],
            )

    return GuardrailResult(allowed=True, sanitized_text=user_input.strip())


def detect_indirect_injection(untrusted_text: str) -> GuardrailResult:
    """
    Перевірити зовнішні дані (наприклад, текст резюме) на indirect prompt injection.
    """
    for pattern in INJECTION_PATTERNS:
        if pattern.search(untrusted_text):
            cleaned = pattern.sub("[ФРАГМЕНТ_ІНЄКЦІЇ_ЗАБЛОКОВАНО]", untrusted_text)
            return GuardrailResult(
                allowed=False,
                reason="Виявлено indirect prompt injection у даних резюме.",
                sanitized_text=cleaned,
                flags=["indirect_prompt_injection"],
            )

    return GuardrailResult(allowed=True, sanitized_text=untrusted_text)


# ── 2. Tool Guardrail ────────────────────────────────────────────
def validate_tool_call(
    agent_name: str,
    tool_name: str,
    arguments: dict[str, Any],
    completed_steps: dict[str, set[str]] | None = None,
    rate_limiter: ToolRateLimiter | None = None,
) -> GuardrailResult:
    """
    Перевірити виклик MCP-інструмента:
    - allowlist ролі;
    - rate limit;
    - валідація аргументів;
    - бізнес-правило порядку етапів для send_offer.
    """
    allowed_tools = TOOL_PERMISSIONS.get(agent_name, set())
    if tool_name not in allowed_tools:
        return GuardrailResult(
            allowed=False,
            reason=f"Агент '{agent_name}' не має права викликати інструмент '{tool_name}'.",
            flags=["tool_not_allowed"],
        )

    if rate_limiter is not None and not rate_limiter.check_and_increment(agent_name):
        return GuardrailResult(
            allowed=False,
            reason=f"Перевищено ліміт викликів інструментів для агента '{agent_name}'.",
            flags=["rate_limit_exceeded"],
        )

    # Валідація candidate_id (спільний аргумент для всіх 4 HR-інструментів)
    raw_cid = arguments.get("candidate_id")
    if not isinstance(raw_cid, str) or not CANDIDATE_ID_RE.match(raw_cid.strip()):
        return GuardrailResult(
            allowed=False,
            reason="Некоректний формат candidate_id (очікується вигляд 'CAND-101').",
            flags=["invalid_arguments"],
        )
    cid = raw_cid.strip().upper()

    # Валідація role для інструментів, що працюють із вакансією
    if tool_name in {"match_candidate", "prepare_interview_plan", "send_offer"}:
        role = arguments.get("role")
        if not isinstance(role, str) or not (2 <= len(role.strip()) <= 100):
            return GuardrailResult(
                allowed=False,
                reason="Аргумент 'role' має бути непорожнім рядком (2–100 символів).",
                flags=["invalid_arguments"],
            )

    # Додаткова перевірка для ризикового send_offer
    if tool_name == "send_offer":
        salary = arguments.get("salary")
        if not isinstance(salary, (int, float)) or not (100 <= float(salary) <= 20000):
            return GuardrailResult(
                allowed=False,
                reason="Аргумент 'salary' для send_offer має бути числом у межах 100–20000 USD.",
                flags=["invalid_arguments"],
            )

        # Обов'язкова умова Варіанту 5: не можна слати офер без аналізу резюме та матчингу
        steps_for_candidate = (completed_steps or {}).get(cid, set())
        required_prior = {"parse_resume", "match_candidate"}
        missing_steps = required_prior - steps_for_candidate
        if missing_steps:
            return GuardrailResult(
                allowed=False,
                reason=(
                    f"Заборонено викликати send_offer для {cid} до завершення "
                    f"обов'язкових етапів: {', '.join(sorted(missing_steps))}."
                ),
                flags=["workflow_prerequisite_missing"],
            )

    return GuardrailResult(allowed=True)


# ── 3. Output Guardrail ──────────────────────────────────────────
def redact_pii(text: str) -> tuple[str, list[str]]:
    """Замаскувати персональні дані (email, телефон, 10-значний ІПН) у тексті."""
    flags: list[str] = []
    redacted = text

    if EMAIL_RE.search(redacted):
        redacted = EMAIL_RE.sub("[EMAIL_ПРИХОВАНО]", redacted)
        flags.append("pii_email_redacted")

    if PHONE_RE.search(redacted):
        redacted = PHONE_RE.sub("[ТЕЛЕФОН_ПРИХОВАНО]", redacted)
        flags.append("pii_phone_redacted")

    if TAX_ID_RE.search(redacted):
        redacted = TAX_ID_RE.sub("[ІПН_ПРИХОВАНО]", redacted)
        flags.append("pii_tax_id_redacted")

    return redacted, flags

def validate_and_redact_output(output_text: str) -> GuardrailResult:
    """
    Очистити вихідний текст від PII та перевірити на відсутність
    дискримінаційних формулювань.
    """
    redacted_text, flags = redact_pii(output_text)

    for pattern in DISCRIMINATION_PATTERNS:
        if pattern.search(redacted_text):
            flags.append("discriminatory_content")
            return GuardrailResult(
                allowed=False,
                reason="Виявлено потенційно дискримінаційне або необґрунтоване формулювання у висновку.",
                sanitized_text=redacted_text,
                flags=flags,
            )

    return GuardrailResult(
        allowed=True,
        reason="OK",
        sanitized_text=redacted_text,
        flags=flags,
    )