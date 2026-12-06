from dataclasses import dataclass, field
from typing import Iterator, Protocol


@dataclass
class Request:
    messages: list[dict]
    max_tokens: int
    temperature: float
    model: str | None = None
    timeout: float | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    text: str
    usage: dict | None = None
    finish_reason: str | None = None


@dataclass
class Result:
    text: str
    provider: str
    model: str
    usage: dict | None = None
    finish_reason: str | None = None
    elapsed: float | None = None
    first_token: float | None = None
    attempts: int = 1
    fallback: bool = False


class ProviderError(Exception):
    def __init__(
        self,
        kind: str,
        message: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.detail = detail


class Provider(Protocol):
    name: str

    def complete(self, request: Request) -> Result: ...

    def stream(self, request: Request) -> Iterator[Chunk]: ...
