"""
Модуль Observability: Langfuse Tracing та Cost Tracking для HR Assistant MAS.

Забезпечує:
- єдину ініціалізацію Langfuse SDK (get_client, @observe, CallbackHandler);
- безпечний fallback, якщо ключі Langfuse ще не задані в .env;
- підрахунок токенів і вартості виконання у USD для порівняння фреймворків.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

load_dotenv()

# Орієнтовні тарифи OpenRouter (USD за 1 млн токенів: input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "google/gemini-2.0-flash-001": (0.10, 0.40),
    "google/gemini-2.5-flash": (0.15, 0.60),
    "anthropic/claude-3.5-haiku": (0.80, 4.00),
}

METRICS_FILE = Path("docs/metrics.json")


def is_langfuse_configured() -> bool:
    """Перевірити, чи задані реальні ключі Langfuse у змінних середовища."""
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not pk or not sk:
        return False
    if "your-public-key" in pk or "your-secret-key" in sk:
        return False
    return True


def get_langfuse_client() -> Any | None:
    """Повернути singleton-клієнт Langfuse або None, якщо ключі не налаштовані."""
    if not is_langfuse_configured():
        return None
    from langfuse import get_client

    return get_client()


def get_langchain_callback_handler() -> Any | None:
    """Повернути Langfuse CallbackHandler для LangChain/LangGraph або None."""
    if not is_langfuse_configured():
        return None
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def flush_traces() -> None:
    """Примусово відправити буферизовані traces у Langfuse перед завершенням скрипта."""
    client = get_langfuse_client()
    if client is not None:
        client.flush()


def traced(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Декоратор для трасування функцій у Langfuse.
    Якщо Langfuse не налаштований, повертає функцію без змін.
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if not is_langfuse_configured():
            return func
        from langfuse import observe

        return observe(name=name)(func)

    return decorator


def check_langfuse_connection() -> dict[str, Any]:
    """Перевірити підключення до Langfuse Cloud і надіслати тестовий span."""
    client = get_langfuse_client()
    if client is None:
        return {
            "connected": False,
            "message": "Ключі LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY ще не заповнені в .env.",
        }

    ok = bool(client.auth_check())
    if ok:
        with client.start_as_current_observation(
            as_type="span",
            name="hr-mas-smoke-test",
            input={"check": "step-4-observability"},
        ) as span:
            span.update(output={"status": "Langfuse підключено успішно"})
        client.flush()

    return {
        "connected": ok,
        "host": os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
        "message": "Підключення до Langfuse успішне, тестовий trace надіслано." if ok else "Помилка авторизації Langfuse.",
    }


@dataclass
class RunMetrics:
    """Метрики одного запуску MAS для порівняльної таблиці та cost tracking."""

    framework: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    duration_sec: float
    timestamp: str


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Розрахувати орієнтовну вартість виклику в USD за тарифами моделі."""
    clean_model = model.removeprefix("openrouter/")
    in_price, out_price = MODEL_PRICING_PER_1M.get(clean_model, (0.20, 0.80))
    cost = (prompt_tokens / 1_000_000) * in_price + (completion_tokens / 1_000_000) * out_price
    return round(cost, 6)


def record_run_metrics(
    framework: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    duration_sec: float,
) -> RunMetrics:
    """Зберегти метрики запуску в docs/metrics.json (оновлює запис для фреймворку)."""
    total_tokens = prompt_tokens + completion_tokens
    metrics = RunMetrics(
        framework=framework,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost_usd(model, prompt_tokens, completion_tokens),
        duration_sec=round(duration_sec, 2),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    existing: dict[str, Any] = {}
    if METRICS_FILE.exists():
        existing = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    existing[framework] = asdict(metrics)

    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics