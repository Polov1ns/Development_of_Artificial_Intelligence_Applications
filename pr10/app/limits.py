from collections import deque
import os
import threading
import time

from dotenv import load_dotenv

load_dotenv()

PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
_WINDOW_SECONDS = 60.0

_lock = threading.Lock()
_hits: dict[str, deque[float]] = {}


class RateLimited(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"Ліміт звернень вичерпано, повторіть через {retry_after:.0f} с.")
        self.retry_after = retry_after


def settings() -> dict:
    return {"per_minute": PER_MINUTE}


def acquire(client: str) -> None:
    if PER_MINUTE <= 0:
        return
    now = time.monotonic()
    cutoff = now - _WINDOW_SECONDS
    with _lock:
        bucket = _hits.setdefault(client, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= PER_MINUTE:
            retry_after = max(1.0, _WINDOW_SECONDS - (now - bucket[0]))
            raise RateLimited(retry_after)
        bucket.append(now)
