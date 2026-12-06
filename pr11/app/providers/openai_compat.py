"""Провайдер поверх OpenAI-сумісного API."""

import time
from typing import Iterator

import openai

from .base import Chunk, ProviderError, Request, Result


def _parse_retry_after(exc: openai.APIStatusError) -> float | None:
    if exc.response is None:
        return None
    raw = exc.response.headers.get("retry-after")
    if not raw:
        return None
    try:
        value = float(raw)
        return value if value >= 0 else None
    except ValueError:
        return None


def _map_sdk_error(exc: Exception) -> ProviderError:
    if isinstance(exc, openai.APITimeoutError):
        return ProviderError(
            "timeout",
            "Провайдер не відповів вчасно.",
            retryable=True,
            detail="api_timeout",
        )
    if isinstance(exc, openai.RateLimitError):
        return ProviderError(
            "rate_limit",
            "Перевищено ліміт запитів провайдера.",
            retryable=True,
            retry_after=_parse_retry_after(exc),
            detail="rate_limit_429",
        )
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError(
            "unavailable",
            "Не вдалося зʼєднатися з провайдером.",
            retryable=True,
            detail="connection_error",
        )
    if isinstance(exc, openai.AuthenticationError):
        return ProviderError(
            "auth",
            "Помилка доступу до провайдера.",
            retryable=False,
            detail="auth_401",
        )
    if isinstance(exc, openai.PermissionDeniedError):
        return ProviderError(
            "auth",
            "Доступ до провайдера заборонено.",
            retryable=False,
            detail="auth_403",
        )
    if isinstance(exc, openai.BadRequestError):
        return ProviderError(
            "bad_request",
            "Провайдер відхилив запит.",
            retryable=False,
            detail="bad_request_400",
        )
    if isinstance(exc, openai.InternalServerError):
        return ProviderError(
            "unavailable",
            "Тимчасовий збій на боці провайдера.",
            retryable=True,
            detail=f"server_{exc.status_code}",
        )
    if isinstance(exc, openai.APIStatusError):
        code = exc.status_code
        if code == 429:
            return ProviderError(
                "rate_limit",
                "Перевищено ліміт запитів провайдера.",
                retryable=True,
                retry_after=_parse_retry_after(exc),
                detail="status_429",
            )
        if code >= 500:
            return ProviderError(
                "unavailable",
                "Тимчасовий збій на боці провайдера.",
                retryable=True,
                detail=f"status_{code}",
            )
        return ProviderError(
            "bad_request",
            "Провайдер відхилив запит.",
            retryable=False,
            detail=f"status_{code}",
        )
    return ProviderError(
        "unknown",
        "Непередбачений збій провайдера.",
        retryable=False,
        detail=type(exc).__name__,
    )


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def complete(self, request: Request) -> Result:
        started = time.perf_counter()
        parts: list[str] = []
        usage: dict | None = None
        finish_reason: str | None = None
        first_token: float | None = None
        actual_model: str | None = None
        for chunk in self.stream(request):
            if chunk.text:
                if first_token is None:
                    first_token = time.perf_counter() - started
                parts.append(chunk.text)
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
            if chunk.model:
                actual_model = chunk.model
        return Result(
            text="".join(parts).strip(),
            provider=self.name,
            model=actual_model or request.model or self.model,
            usage=usage,
            finish_reason=finish_reason,
            elapsed=time.perf_counter() - started,
            first_token=first_token,
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        model = request.model or self.model
        timeout = request.timeout if request.timeout is not None else self.timeout
        client = self._client.with_options(timeout=timeout)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
        except Exception as exc:
            raise _map_sdk_error(exc) from exc

        try:
            for item in response:
                delta = item.choices[0].delta.content if item.choices else None
                finish_reason = item.choices[0].finish_reason if item.choices else None
                item_model = getattr(item, "model", None)
                usage_obj = getattr(item, "usage", None)
                usage = usage_obj.model_dump(exclude_none=True) if usage_obj is not None else None
                if delta or usage is not None or finish_reason is not None or item_model:
                    yield Chunk(
                        text=delta or "",
                        usage=usage,
                        finish_reason=finish_reason,
                        model=item_model,
                    )
        except Exception as exc:
            raise _map_sdk_error(exc) from exc
        finally:
            close_fn = getattr(response, "close", None)
            if callable(close_fn):
                close_fn()
