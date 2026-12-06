"""Кеш відповідей: однакове питання — одна оплата."""

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()

ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
CACHE_FILE = os.getenv("CACHE_FILE", "state/cache.json")

_lock = threading.Lock()
_entries: dict[str, dict] = {}
_hits = 0
_misses = 0
_bypassed = 0
_loaded = False


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {
        "enabled": ENABLED,
        "ttl_seconds": TTL_SECONDS,
        "max_entries": MAX_ENTRIES,
        "file": CACHE_FILE or None,
    }


def _load_unlocked() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    if not path.exists():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            now = time.time()
            for key, item in raw.items():
                if isinstance(item, dict) and float(item.get("expires_at", 0)) > now:
                    _entries[key] = item
    except (OSError, ValueError):
        pass


def _save_unlocked() -> None:
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cache-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(_entries, f, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _prune_expired_unlocked(now: float) -> bool:
    expired = [k for k, v in _entries.items() if float(v.get("expires_at", 0)) <= now]
    for k in expired:
        _entries.pop(k, None)
    return bool(expired)


def make_key(request: Request, prompt_version: str, *, provider: str | None = None) -> str:
    """Ключ кешу для запиту: лише те, що впливає на відповідь."""
    payload = {
        "provider": provider or request.metadata.get("provider"),
        "model": request.model,
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_bypass() -> None:
    """Зафіксувати обхід кешу (прапорець fresh)."""
    global _bypassed
    with _lock:
        _bypassed += 1


def get(key: str) -> Result | None:
    """Результат за ключем, якщо він є й не прострочений; інакше `None`."""
    global _hits, _misses
    if not ENABLED:
        return None
    now = time.time()
    with _lock:
        _load_unlocked()
        changed = _prune_expired_unlocked(now)
        entry = _entries.get(key)
        if entry is None:
            _misses += 1
            if changed:
                _save_unlocked()
            return None
        _hits += 1
        if changed:
            _save_unlocked()
        return Result(
            text=entry["text"],
            provider=entry["provider"],
            model=entry["model"],
            usage=entry.get("usage"),
            finish_reason=entry.get("finish_reason"),
            elapsed=0.0,
            first_token=0.0,
            attempts=0,
            fallback=False,
            cost=entry.get("cost"),
            cost_estimated=bool(entry.get("cost_estimated", False)),
            cached=True,
        )


def put(key: str, result: Result) -> None:
    """Зберегти результат. Коли кеш вимкнено — нічого не робити."""
    if not ENABLED or result.cached or not result.text:
        return
    now = time.time()
    with _lock:
        _load_unlocked()
        _prune_expired_unlocked(now)
        while len(_entries) >= max(1, MAX_ENTRIES):
            oldest_key = min(_entries, key=lambda k: float(_entries[k].get("created_at", 0)))
            _entries.pop(oldest_key, None)
        _entries[key] = {
            "text": result.text,
            "provider": result.provider,
            "model": result.model,
            "usage": result.usage,
            "finish_reason": result.finish_reason,
            "cost": result.cost,
            "cost_estimated": result.cost_estimated,
            "created_at": now,
            "expires_at": now + TTL_SECONDS,
        }
        _save_unlocked()


def stats() -> dict:
    """Лічильники для `GET /api/usage` і сторінки."""
    now = time.time()
    with _lock:
        _load_unlocked()
        _prune_expired_unlocked(now)
        return {
            "enabled": ENABLED,
            "hits": _hits,
            "misses": _misses,
            "bypassed": _bypassed,
            "entries": len(_entries),
        }
