"""Підставний провайдер: імітує streaming, usage та збої на вимогу."""

import json
import os
import random
import time
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")

_SAMPLES_PATH = Path(__file__).resolve().parent.parent.parent / "samples" / "requests.json"
_REPLIES: dict[str, str] = {}
if _SAMPLES_PATH.exists():
    for _item in json.loads(_SAMPLES_PATH.read_text(encoding="utf-8")):
        if _item.get("id") and _item.get("reply_example"):
            _REPLIES[_item["id"]] = _item["reply_example"]


def _split_chunks(text: str) -> list[str]:
    words = text.split(" ")
    chunks: list[str] = []
    for idx in range(0, len(words), 2):
        piece = " ".join(words[idx : idx + 2])
        if idx + 2 < len(words):
            piece += " "
        chunks.append(piece)
    return chunks or [text]


class MockProvider:
    name = "mock"
    model = "mock-1"

    def _reply_for(self, request: Request) -> str:
        req_id = str(request.metadata.get("request_id") or "")
        if req_id in _REPLIES:
            return _REPLIES[req_id]
        return "Дякуємо за звернення! Оператор підтримки «Сузірʼя» перевірить деталі та відповість вам найближчим часом."

    def _should_fail(self, request: Request) -> tuple[bool, str]:
        rate = request.metadata.get("mock_failure_rate")
        if rate is None:
            rate = float(os.getenv("MOCK_FAILURE_RATE", str(FAILURE_RATE)))
        kind = request.metadata.get("mock_failure_kind")
        if kind is None:
            kind = os.getenv("MOCK_FAILURE_KIND", FAILURE_KIND)
        return random.random() < float(rate), str(kind)

    def complete(self, request: Request) -> Result:
        started = time.perf_counter()
        parts: list[str] = []
        usage: dict | None = None
        finish_reason: str | None = None
        first_token: float | None = None
        for chunk in self.stream(request):
            if chunk.text:
                if first_token is None:
                    first_token = time.perf_counter() - started
                parts.append(chunk.text)
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
        return Result(
            text="".join(parts).strip(),
            provider=self.name,
            model=self.model,
            usage=usage,
            finish_reason=finish_reason,
            elapsed=time.perf_counter() - started,
            first_token=first_token,
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        first_delay = int(os.getenv("MOCK_FIRST_DELAY_MS", str(FIRST_DELAY_MS))) / 1000.0
        chunk_delay = int(os.getenv("MOCK_DELAY_MS", str(DELAY_MS))) / 1000.0
        should_fail, kind = self._should_fail(request)

        if should_fail and kind == "auth":
            raise ProviderError(
                "auth",
                "Помилка доступу до провайдера.",
                retryable=False,
                detail="mock_auth",
            )
        if should_fail and kind == "bad_request":
            raise ProviderError(
                "bad_request",
                "Провайдер відхилив запит.",
                retryable=False,
                detail="mock_bad_request",
            )
        if should_fail and kind == "timeout":
            silence = (request.timeout or 20.0) + 2.0
            time.sleep(silence)
            raise ProviderError(
                "timeout",
                "Провайдер не відповів вчасно.",
                retryable=True,
                detail="mock_timeout",
            )

        if first_delay > 0:
            time.sleep(first_delay)

        if should_fail and kind == "rate_limit":
            retry_after = float(os.getenv("MOCK_RETRY_AFTER", "2.0"))
            raise ProviderError(
                "rate_limit",
                "Перевищено ліміт запитів провайдера.",
                retryable=True,
                retry_after=retry_after,
                detail="mock_rate_limit",
            )
        if should_fail and kind == "unavailable":
            raise ProviderError(
                "unavailable",
                "Тимчасовий збій на боці провайдера.",
                retryable=True,
                detail="mock_unavailable",
            )

        parts = _split_chunks(self._reply_for(request))
        total_chars = sum(len(p) for p in parts)
        input_chars = sum(len(str(m.get("content", ""))) for m in request.messages)
        prompt_tokens = max(40, input_chars // 3)
        completion_tokens = max(10, total_chars // 3)
        fail_at = min(4, max(2, len(parts) // 3))

        for idx, part in enumerate(parts):
            if idx > 0 and chunk_delay > 0:
                time.sleep(chunk_delay)
            if should_fail and kind == "mid_stream" and idx == fail_at:
                raise ProviderError(
                    "unavailable",
                    "Зʼєднання з провайдером обірвалося під час передачі.",
                    retryable=True,
                    detail="mock_mid_stream",
                )
            is_last = idx == len(parts) - 1
            usage = (
                {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
                if is_last
                else None
            )
            yield Chunk(
                text=part,
                usage=usage,
                finish_reason="stop" if is_last else None,
                model=self.model,
            )
