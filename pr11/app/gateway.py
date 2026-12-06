"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до провайдера."""

import logging
import os
import queue
import random
import threading
import time
from dataclasses import replace
from typing import Callable

from dotenv import load_dotenv

from . import budget, cache, costs
from .providers.base import Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()

log = logging.getLogger("app.gateway")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "6"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))

MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

_semaphore = threading.Semaphore(max(1, MAX_CONCURRENT))


def settings() -> dict:
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    if name == "mock":
        return MockProvider()
    base_url = os.getenv("LLM_BASE_URL", "")
    api_key = os.getenv("LLM_API_KEY", "")
    if not api_key or not base_url:
        raise ProviderError(
            "auth",
            "Не налаштовано доступ до провайдера моделі.",
            retryable=False,
            detail="missing_credentials",
        )
    model_name = MODEL if name == "openai" else name
    if not model_name:
        raise ProviderError(
            "bad_request",
            "Не вказано назву моделі.",
            retryable=False,
            detail="missing_model",
        )
    return OpenAICompatProvider(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        timeout=TIMEOUT,
    )


def _usage_fields(usage: dict | None) -> dict:
    if not isinstance(usage, dict):
        return {"tokens_in": None, "tokens_out": None, "tokens_cached": None}
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = details.get("cached_tokens") if isinstance(details, dict) else None
    return {
        "tokens_in": usage.get("prompt_tokens"),
        "tokens_out": usage.get("completion_tokens"),
        "tokens_cached": cached_tokens,
    }


def _meta_fields(request: Request, cache_key: str) -> dict:
    meta = request.metadata or {}
    return {
        "request_id": meta.get("http_request_id"),
        "draft_id": meta.get("draft_id"),
        "sample_id": meta.get("request_id"),
        "client": meta.get("client"),
        "prompt_version": meta.get("prompt_version"),
        "fresh": bool(meta.get("fresh", False)),
        "cache_key": cache_key,
    }


def _sleep_cancellable(seconds: float, is_cancelled: Callable[[], bool]) -> bool:
    end = time.monotonic() + seconds
    while True:
        if is_cancelled():
            return False
        left = end - time.monotonic()
        if left <= 0:
            return True
        time.sleep(min(0.1, left))


def _acquire_slot(
    deadline: float,
    attempt: int,
    provider_name: str,
    is_fallback: bool,
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
) -> float:
    wait_start = time.monotonic()
    if _semaphore.acquire(blocking=False):
        return 0.0
    on_status(
        {
            "status": "queued",
            "attempt": attempt,
            "max_attempts": MAX_ATTEMPTS,
            "provider": provider_name,
            "fallback": is_fallback,
            "detail": "очікування вільного слота",
        }
    )
    while True:
        if is_cancelled():
            raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ProviderError(
                "timeout",
                "Вичерпано загальний час очікування відповіді.",
                retryable=False,
                detail="total_timeout_in_queue",
            )
        if _semaphore.acquire(timeout=min(0.15, remaining)):
            return (time.monotonic() - wait_start) * 1000.0


def _stream_once(
    provider: Provider,
    request: Request,
    deadline: float,
    on_delta: Callable[[str], None],
    is_cancelled: Callable[[], bool],
    overall_start: float,
) -> tuple[Result, bool]:
    attempt_start = time.monotonic()
    remaining_total = deadline - attempt_start
    if remaining_total <= 0:
        raise ProviderError(
            "timeout",
            "Вичерпано загальний час очікування відповіді.",
            retryable=False,
            detail="total_timeout",
        )

    attempt_timeout = min(TIMEOUT, remaining_total)
    attempt_req = replace(request, timeout=attempt_timeout)
    q: queue.Queue[tuple[str, object]] = queue.Queue()
    stop_flag = threading.Event()

    def _reader() -> None:
        stream_iter = None
        try:
            stream_iter = provider.stream(attempt_req)
            for chunk in stream_iter:
                if stop_flag.is_set():
                    break
                q.put(("chunk", chunk))
            if not stop_flag.is_set():
                q.put(("end", None))
        except ProviderError as exc:
            if not stop_flag.is_set():
                q.put(("error", exc))
        except Exception as exc:
            if not stop_flag.is_set():
                q.put(
                    (
                        "error",
                        ProviderError(
                            "unknown",
                            "Непередбачений збій провайдера.",
                            retryable=False,
                            detail=type(exc).__name__,
                        ),
                    )
                )
        finally:
            if stream_iter is not None:
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

    worker = threading.Thread(target=_reader, daemon=True)
    worker.start()

    parts: list[str] = []
    usage: dict | None = None
    finish_reason: str | None = None
    actual_model: str | None = None
    first_token: float | None = None
    last_activity = attempt_start
    emitted_any = False

    try:
        while True:
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False)

            now = time.monotonic()
            if now >= deadline:
                raise ProviderError(
                    "timeout",
                    "Вичерпано загальний час очікування відповіді.",
                    retryable=False,
                    detail="total_timeout",
                )

            if first_token is None:
                phase_deadline = min(attempt_start + TIMEOUT, deadline)
                timeout_kind = "attempt_timeout"
                timeout_msg = "Провайдер не відповів вчасно."
            else:
                phase_deadline = min(last_activity + IDLE_TIMEOUT, deadline)
                timeout_kind = "idle_timeout"
                timeout_msg = "Провайдер перестав надсилати фрагменти."

            wait_for = phase_deadline - now
            if wait_for <= 0:
                if now >= deadline:
                    raise ProviderError(
                        "timeout",
                        "Вичерпано загальний час очікування відповіді.",
                        retryable=False,
                        detail="total_timeout",
                    )
                raise ProviderError(
                    "timeout",
                    timeout_msg,
                    retryable=True,
                    detail=timeout_kind,
                )

            try:
                kind, payload = q.get(timeout=min(0.15, wait_for))
            except queue.Empty:
                continue

            if kind == "chunk":
                chunk = payload
                if chunk.text:
                    if first_token is None:
                        first_token = time.monotonic() - attempt_start
                    emitted_any = True
                    parts.append(chunk.text)
                    on_delta(chunk.text)
                    last_activity = time.monotonic()
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason
                if getattr(chunk, "model", None):
                    actual_model = chunk.model
            elif kind == "error":
                raise payload
            elif kind == "end":
                break
    except ProviderError as exc:
        partial = "".join(parts).strip()
        exc._partial_text = partial  # type: ignore[attr-defined]
        exc._first_token = first_token  # type: ignore[attr-defined]
        exc._attempt_elapsed = time.monotonic() - attempt_start  # type: ignore[attr-defined]
        raise
    finally:
        stop_flag.set()

    text = "".join(parts).strip()
    if not text:
        err = ProviderError(
            "unavailable",
            "Провайдер повернув порожню відповідь.",
            retryable=True,
            detail="empty_response",
        )
        err._partial_text = ""  # type: ignore[attr-defined]
        err._first_token = first_token  # type: ignore[attr-defined]
        err._attempt_elapsed = time.monotonic() - attempt_start  # type: ignore[attr-defined]
        raise err

    return (
        Result(
            text=text,
            provider=provider.name,
            model=actual_model or request.model or getattr(provider, "model", MODEL or ""),
            usage=usage,
            finish_reason=finish_reason,
            elapsed=time.monotonic() - overall_start,
            first_token=first_token,
        ),
        emitted_any,
    )


def _run_with_retries(
    provider: Provider,
    request: Request,
    deadline: float,
    overall_start: float,
    is_fallback: bool,
    cache_key: str,
    on_delta: Callable[[str], None],
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
    had_output_before: bool,
) -> tuple[Result, bool]:
    meta = _meta_fields(request, cache_key)
    input_chars = request.metadata.get("input_chars")
    last_error: ProviderError | None = None
    emitted_ever = had_output_before

    for attempt in range(1, max(1, MAX_ATTEMPTS) + 1):
        if is_cancelled():
            raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False)

        if time.monotonic() >= deadline:
            if last_error is not None:
                raise last_error
            raise ProviderError(
                "timeout",
                "Вичерпано загальний час очікування відповіді.",
                retryable=False,
                detail="total_timeout",
            )

        try:
            budget.check()
        except budget.BudgetExceeded as exc:
            log.warning(
                "llm.budget_exceeded",
                extra={
                    **meta,
                    "provider": provider.name,
                    "attempt": attempt,
                    "spent": exc.spent,
                    "limit": exc.limit,
                    "resets_at": exc.resets_at,
                },
            )
            raise ProviderError(
                "budget",
                str(exc),
                retryable=False,
                detail="budget_exceeded",
            ) from exc

        queue_wait_ms = _acquire_slot(deadline, attempt, provider.name, is_fallback, on_status, is_cancelled)
        attempt_start = time.monotonic()
        req_model = request.model or getattr(provider, "model", MODEL or "")
        try:
            status_payload: dict = {
                "status": "running",
                "attempt": attempt,
                "max_attempts": MAX_ATTEMPTS,
                "provider": provider.name,
                "model": req_model,
                "fallback": is_fallback,
            }
            if emitted_ever:
                status_payload["reset_text"] = True
                emitted_ever = False
            on_status(status_payload)

            log.info(
                "llm.attempt.start",
                extra={
                    **meta,
                    "provider": provider.name,
                    "model": req_model,
                    "fallback": is_fallback,
                    "attempt": attempt,
                    "queue_wait_ms": round(queue_wait_ms, 1),
                },
            )

            try:
                result, emitted = _stream_once(
                    provider,
                    request,
                    deadline,
                    on_delta,
                    is_cancelled,
                    overall_start,
                )
                result.attempts = attempt
                result.fallback = is_fallback
                cost, cost_estimated = costs.estimate(
                    result.usage,
                    provider=result.provider,
                    model=result.model,
                    text=result.text,
                    input_chars=input_chars,
                )
                result.cost = cost
                result.cost_estimated = cost_estimated
                budget.record(cost)

                attempt_ms = round((time.monotonic() - attempt_start) * 1000, 1)
                ttft_ms = round(result.first_token * 1000, 1) if result.first_token is not None else None
                log_fn = log.warning if (attempt > 1 or is_fallback) else log.info
                log_fn(
                    "llm.attempt",
                    extra={
                        **meta,
                        "provider": result.provider,
                        "model": result.model,
                        "fallback": is_fallback,
                        "attempt": attempt,
                        "cached": False,
                        "queue_wait_ms": round(queue_wait_ms, 1),
                        "first_token_ms": ttft_ms,
                        "duration_ms": attempt_ms,
                        "status": "ok",
                        "kind": None,
                        "finish_reason": result.finish_reason,
                        **_usage_fields(result.usage),
                        "cost": cost,
                        "cost_estimated": cost_estimated,
                    },
                )
                return result, emitted_ever or emitted
            except ProviderError as exc:
                partial_text = getattr(exc, "_partial_text", "")
                p_first = getattr(exc, "_first_token", None)
                attempt_ms = round((time.monotonic() - attempt_start) * 1000, 1)
                ttft_ms = round(p_first * 1000, 1) if p_first is not None else None

                if partial_text:
                    p_cost, p_est = costs.estimate(
                        None,
                        provider=provider.name,
                        model=req_model,
                        text=partial_text,
                        input_chars=input_chars,
                    )
                    budget.record(p_cost)
                else:
                    p_cost, p_est = (0.0, False)

                if exc.kind == "cancelled":
                    log.info(
                        "llm.attempt",
                        extra={
                            **meta,
                            "provider": provider.name,
                            "model": req_model,
                            "fallback": is_fallback,
                            "attempt": attempt,
                            "cached": False,
                            "queue_wait_ms": round(queue_wait_ms, 1),
                            "first_token_ms": ttft_ms,
                            "duration_ms": attempt_ms,
                            "status": "cancelled",
                            "kind": exc.kind,
                            "cost": p_cost,
                            "cost_estimated": p_est,
                        },
                    )
                    raise

                emitted_ever = emitted_ever or bool(partial_text)
                last_error = exc
                log.warning(
                    "llm.attempt",
                    extra={
                        **meta,
                        "provider": provider.name,
                        "model": req_model,
                        "fallback": is_fallback,
                        "attempt": attempt,
                        "cached": False,
                        "queue_wait_ms": round(queue_wait_ms, 1),
                        "first_token_ms": ttft_ms,
                        "duration_ms": attempt_ms,
                        "status": "failed",
                        "kind": exc.kind,
                        "detail": exc.detail,
                        "retryable": exc.retryable,
                        "cost": p_cost,
                        "cost_estimated": p_est,
                    },
                )
        finally:
            _semaphore.release()

        if not last_error.retryable or attempt >= MAX_ATTEMPTS:
            break

        exp_delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1))) * random.uniform(0.5, 1.5)
        delay = max(exp_delay, last_error.retry_after) if last_error.retry_after is not None else exp_delay
        remaining = deadline - time.monotonic()
        if delay >= remaining:
            log.warning(
                "llm.retry_skipped",
                extra={
                    **meta,
                    "provider": provider.name,
                    "attempt": attempt,
                    "retry_delay_s": round(delay, 2),
                    "remaining_s": round(max(0.0, remaining), 2),
                },
            )
            break

        on_status(
            {
                "status": "running",
                "attempt": attempt,
                "max_attempts": MAX_ATTEMPTS,
                "provider": provider.name,
                "fallback": is_fallback,
                "detail": f"пауза {delay:.1f} с перед повтором",
            }
        )
        if not _sleep_cancellable(delay, is_cancelled):
            raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False)

    assert last_error is not None
    raise last_error


def generate(
    request: Request,
    on_delta: Callable[[str], None],
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
) -> Result:
    overall_start = time.monotonic()
    deadline = overall_start + TOTAL_TIMEOUT
    prompt_version = str(request.metadata.get("prompt_version") or "")
    fresh = bool(request.metadata.get("fresh", False))
    cache_key = cache.make_key(request, prompt_version, provider=PROVIDER)
    meta = _meta_fields(request, cache_key)

    if fresh:
        if cache.ENABLED:
            cache.record_bypass()
            log.info("llm.cache_bypass", extra={**meta, "provider": PROVIDER, "model": request.model})
    else:
        cached_result = cache.get(cache_key)
        if cached_result is not None:
            on_status(
                {
                    "status": "running",
                    "attempt": 0,
                    "max_attempts": MAX_ATTEMPTS,
                    "provider": cached_result.provider,
                    "model": cached_result.model,
                    "fallback": False,
                    "cached": True,
                }
            )
            on_delta(cached_result.text)
            log.info(
                "llm.cache_hit",
                extra={
                    **meta,
                    "provider": cached_result.provider,
                    "model": cached_result.model,
                    "cached": True,
                    "status": "ok",
                    "duration_ms": 0.0,
                    **_usage_fields(cached_result.usage),
                    "cost": cached_result.cost,
                    "cost_estimated": cached_result.cost_estimated,
                },
            )
            return cached_result

    try:
        primary = make_provider(PROVIDER)
        result, _ = _run_with_retries(
            primary,
            request,
            deadline,
            overall_start,
            False,
            cache_key,
            on_delta,
            on_status,
            is_cancelled,
            False,
        )
        if result.finish_reason in (None, "stop"):
            cache.put(cache_key, result)
        log_fn = log.warning if (result.attempts > 1 or result.fallback) else log.info
        log_fn(
            "llm.done",
            extra={
                **meta,
                "provider": result.provider,
                "model": result.model,
                "attempts": result.attempts,
                "fallback": result.fallback,
                "cached": False,
                "duration_ms": round((result.elapsed or 0.0) * 1000, 1),
                **_usage_fields(result.usage),
                "cost": result.cost,
                "cost_estimated": result.cost_estimated,
            },
        )
        return result
    except ProviderError as primary_err:
        if primary_err.kind == "cancelled" or is_cancelled():
            raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False) from primary_err
        if primary_err.kind == "budget" or FALLBACK == "none" or time.monotonic() >= deadline:
            log.error(
                "llm.failed",
                extra={
                    **meta,
                    "provider": PROVIDER,
                    "kind": primary_err.kind,
                    "detail": primary_err.detail,
                    "duration_ms": round((time.monotonic() - overall_start) * 1000, 1),
                },
            )
            raise

        log.warning(
            "llm.fallback",
            extra={
                **meta,
                "from_provider": PROVIDER,
                "to_provider": FALLBACK,
                "kind": primary_err.kind,
            },
        )
        fb_provider = make_provider(FALLBACK)
        fb_request = replace(
            request,
            model=None if FALLBACK == "mock" else FALLBACK,
        )
        try:
            result, _ = _run_with_retries(
                fb_provider,
                fb_request,
                deadline,
                overall_start,
                True,
                cache_key,
                on_delta,
                on_status,
                is_cancelled,
                True,
            )
            log.warning(
                "llm.done",
                extra={
                    **meta,
                    "provider": result.provider,
                    "model": result.model,
                    "attempts": result.attempts,
                    "fallback": True,
                    "cached": False,
                    "duration_ms": round((result.elapsed or 0.0) * 1000, 1),
                    **_usage_fields(result.usage),
                    "cost": result.cost,
                    "cost_estimated": result.cost_estimated,
                },
            )
            return result
        except ProviderError as fb_err:
            if fb_err.kind != "cancelled":
                log.error(
                    "llm.failed",
                    extra={
                        **meta,
                        "provider": fb_provider.name,
                        "fallback": True,
                        "kind": fb_err.kind,
                        "detail": fb_err.detail,
                        "duration_ms": round((time.monotonic() - overall_start) * 1000, 1),
                    },
                )
            raise
