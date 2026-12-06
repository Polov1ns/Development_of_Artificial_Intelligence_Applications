import logging
import os
import queue
import random
import threading
import time
from dataclasses import replace
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()

logger = logging.getLogger("pr10.gateway")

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
) -> bool:
    if _semaphore.acquire(blocking=False):
        return True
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
            return True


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
                        first_token = time.monotonic() - overall_start
                    emitted_any = True
                    parts.append(chunk.text)
                    on_delta(chunk.text)
                    last_activity = time.monotonic()
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason
            elif kind == "error":
                raise payload
            elif kind == "end":
                break
    finally:
        stop_flag.set()

    text = "".join(parts).strip()
    if not text:
        raise ProviderError(
            "unavailable",
            "Провайдер повернув порожню відповідь.",
            retryable=True,
            detail="empty_response",
        )

    return (
        Result(
            text=text,
            provider=provider.name,
            model=request.model or getattr(provider, "model", MODEL or ""),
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
    on_delta: Callable[[str], None],
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
    had_output_before: bool,
) -> tuple[Result, bool]:
    req_id = request.metadata.get("request_id", "-")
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

        _acquire_slot(deadline, attempt, provider.name, is_fallback, on_status, is_cancelled)
        try:
            status_payload: dict = {
                "status": "running",
                "attempt": attempt,
                "max_attempts": MAX_ATTEMPTS,
                "provider": provider.name,
                "model": request.model or getattr(provider, "model", MODEL or ""),
                "fallback": is_fallback,
            }
            if emitted_ever:
                status_payload["reset_text"] = True
                emitted_ever = False
            on_status(status_payload)

            logger.info(
                "request=%s provider=%s fallback=%s attempt=%d/%d start",
                req_id,
                provider.name,
                is_fallback,
                attempt,
                MAX_ATTEMPTS,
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
                logger.info(
                    "request=%s provider=%s fallback=%s attempt=%d/%d ok total=%.2fs ttft=%s",
                    req_id,
                    result.provider,
                    is_fallback,
                    attempt,
                    MAX_ATTEMPTS,
                    result.elapsed or 0.0,
                    f"{result.first_token:.2f}s" if result.first_token is not None else "n/a",
                )
                return result, emitted_ever or emitted
            except ProviderError as exc:
                if exc.kind == "cancelled":
                    raise
                emitted_ever = emitted_ever or (exc.detail in {"idle_timeout", "mock_mid_stream"})
                last_error = exc
                logger.warning(
                    "request=%s provider=%s fallback=%s attempt=%d/%d failed kind=%s retryable=%s detail=%s",
                    req_id,
                    provider.name,
                    is_fallback,
                    attempt,
                    MAX_ATTEMPTS,
                    exc.kind,
                    exc.retryable,
                    exc.detail,
                )
        finally:
            _semaphore.release()

        if not last_error.retryable or attempt >= MAX_ATTEMPTS:
            break

        exp_delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1))) * random.uniform(0.5, 1.5)
        delay = max(exp_delay, last_error.retry_after) if last_error.retry_after is not None else exp_delay
        remaining = deadline - time.monotonic()
        if delay >= remaining:
            logger.warning(
                "request=%s retry_delay=%.2fs exceeds remaining_budget=%.2fs",
                req_id,
                delay,
                max(0.0, remaining),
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
    had_output = False

    try:
        primary = make_provider(PROVIDER)
        result, _ = _run_with_retries(
            primary,
            request,
            deadline,
            overall_start,
            False,
            on_delta,
            on_status,
            is_cancelled,
            had_output,
        )
        return result
    except ProviderError as primary_err:
        if primary_err.kind == "cancelled" or is_cancelled():
            raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False) from primary_err
        if FALLBACK == "none" or time.monotonic() >= deadline:
            raise

        logger.warning(
            "request=%s switching to fallback=%s after primary error kind=%s",
            request.metadata.get("request_id", "-"),
            FALLBACK,
            primary_err.kind,
        )
        fb_provider = make_provider(FALLBACK)
        fb_request = replace(
            request,
            model=None if FALLBACK == "mock" else FALLBACK,
        )
        result, _ = _run_with_retries(
            fb_provider,
            fb_request,
            deadline,
            overall_start,
            True,
            on_delta,
            on_status,
            is_cancelled,
            True,
        )
        return result
