"""Вартість виклику: токени → гроші."""

import os

from dotenv import load_dotenv

load_dotenv()

# Ціни за мільйон токенів, у доларах.
PRICE_INPUT = float(os.getenv("LLM_PRICE_INPUT_PER_1M", "0.30"))
PRICE_OUTPUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_1M", "2.50"))
_cached = os.getenv("LLM_PRICE_CACHED_INPUT_PER_1M", "")
PRICE_CACHED_INPUT = float(_cached) if _cached else PRICE_INPUT * 0.25
MOCK_BILLABLE = os.getenv("MOCK_BILLABLE", "1") == "1"


def settings() -> dict:
    """Чинні ціни — для сторінки й журналу."""
    return {
        "input_per_1m": PRICE_INPUT,
        "output_per_1m": PRICE_OUTPUT,
        "cached_input_per_1m": PRICE_CACHED_INPUT,
        "mock_billable": MOCK_BILLABLE,
        "currency": "USD",
    }


def estimate(
    usage: dict | None,
    *,
    provider: str | None = None,
    model: str | None = None,
    text: str | None = None,
    input_chars: int | None = None,
) -> tuple[float | None, bool]:
    """Оцінити вартість одного звертання до провайдера.

    Повертає пару: вартість у доларах (або `None`, якщо її не визначити)
    і ознаку `cost_estimated` (чи це оцінка без фактичного `usage`).
    """
    if provider == "mock" and not MOCK_BILLABLE:
        return 0.0, False

    if isinstance(usage, dict) and (
        usage.get("prompt_tokens") is not None or usage.get("completion_tokens") is not None
    ):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        cached_tokens = min(cached_tokens, prompt_tokens)
        uncached_prompt = max(0, prompt_tokens - cached_tokens)
        cost = (
            uncached_prompt * PRICE_INPUT
            + cached_tokens * PRICE_CACHED_INPUT
            + completion_tokens * PRICE_OUTPUT
        ) / 1_000_000.0
        return round(cost, 6), False

    # Якщо usage відсутній (обрив потоку або провайдер не підтримує), оцінюємо за довжиною тексту.
    if text or input_chars:
        est_in = max(1, input_chars // 3) if input_chars else 0
        est_out = max(1, len(text) // 3) if text else 0
        cost = (est_in * PRICE_INPUT + est_out * PRICE_OUTPUT) / 1_000_000.0
        return round(cost, 6), True

    return None, True
