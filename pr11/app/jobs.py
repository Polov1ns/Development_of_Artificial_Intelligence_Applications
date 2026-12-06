"""Фонові задачі: чернетка генерується у фоновому потоці зі збереженням контексту."""

from concurrent.futures import ThreadPoolExecutor
import contextvars
import datetime
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

from . import drafting, gateway, telemetry
from .providers.base import ProviderError

log = logging.getLogger("app.jobs")

TERMINAL = {"done", "failed", "cancelled"}
MAX_STORED_DRAFTS = 200


class DraftNotFoundError(Exception):
    pass


class DraftAlreadyFinishedError(Exception):
    def __init__(self, status: str) -> None:
        super().__init__(f"Чернетку вже завершено зі статусом {status}.")
        self.status = status


@dataclass
class Draft:
    draft_id: str
    request_id: str
    client: str
    http_request_id: str = ""
    fresh: bool = False
    prompt_version: str = drafting.PROMPT_VERSION
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    cached: bool = False
    cost: float | None = None
    cost_estimated: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_cancel_events: dict[str, threading.Event] = {}
_lock = threading.Lock()
_changed = threading.Condition(_lock)
_executor = ThreadPoolExecutor(max_workers=max(4, gateway.MAX_CONCURRENT * 2))


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _prune_locked() -> None:
    if len(_order) <= MAX_STORED_DRAFTS:
        return
    keep: list[str] = []
    removed = 0
    target_remove = len(_order) - MAX_STORED_DRAFTS
    for draft_id in reversed(_order):
        draft = _drafts.get(draft_id)
        if removed < target_remove and draft is not None and draft.status in TERMINAL:
            _drafts.pop(draft_id, None)
            _cancel_events.pop(draft_id, None)
            removed += 1
        else:
            keep.append(draft_id)
    _order[:] = list(reversed(keep))


def new_draft(request_id: str, client: str, *, http_request_id: str = "", fresh: bool = False) -> Draft:
    draft = Draft(
        draft_id=uuid.uuid4().hex[:8],
        request_id=request_id,
        client=client,
        http_request_id=http_request_id,
        fresh=fresh,
        created_at=_now(),
        updated_at=_now(),
    )
    with _changed:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
        _cancel_events[draft.draft_id] = threading.Event()
        _prune_locked()
        _append_event_locked(
            draft,
            "status",
            {"status": "queued", "attempt": 0, "provider": None, "fallback": False},
        )
    return draft


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    with _lock:
        return [_drafts[i] for i in _order[:limit] if i in _drafts]


def _append_event_locked(draft: Draft, event: str, data: dict | None = None) -> None:
    draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
    draft.updated_at = _now()
    _changed.notify_all()


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    with _changed:
        _append_event_locked(draft, event, data)


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


def _run_job(draft: Draft, sample: dict, cancel_event: threading.Event) -> None:
    started = time.perf_counter()

    def on_delta(chunk_text: str) -> None:
        with _changed:
            if draft.status in TERMINAL or cancel_event.is_set():
                return
            if "first_token" not in draft.elapsed:
                draft.elapsed["first_token"] = round(time.perf_counter() - started, 3)
            draft.text += chunk_text
            _append_event_locked(draft, "delta", {"text": chunk_text})

    def on_status(info: dict) -> None:
        with _changed:
            if draft.status in TERMINAL or cancel_event.is_set():
                return
            if info.get("reset_text"):
                draft.text = ""
                draft.elapsed.pop("first_token", None)
            if "status" in info:
                draft.status = info["status"]
            if "attempt" in info:
                draft.attempts = info["attempt"]
            if "provider" in info:
                draft.provider = info["provider"]
            if "model" in info:
                draft.model = info["model"]
            if "fallback" in info:
                draft.fallback = bool(info["fallback"])
            if "cached" in info:
                draft.cached = bool(info["cached"])
            _append_event_locked(draft, "status", info)

    try:
        req = drafting.build_request(sample, fresh=draft.fresh)
        req.metadata["draft_id"] = draft.draft_id
        req.metadata["http_request_id"] = draft.http_request_id
        req.metadata["client"] = draft.client

        result = gateway.generate(req, on_delta, on_status, cancel_event.is_set)
        warnings = drafting.check(result.text, sample)
        with _changed:
            if cancel_event.is_set() or draft.status == "cancelled":
                if draft.status != "cancelled":
                    draft.status = "cancelled"
                    _append_event_locked(draft, "cancelled", {})
                log.info(
                    "draft.cancelled",
                    extra={
                        "request_id": draft.http_request_id,
                        "draft_id": draft.draft_id,
                        "sample_id": draft.request_id,
                        "client": draft.client,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    },
                )
                return
            draft.status = "done"
            draft.text = result.text
            draft.provider = result.provider
            draft.model = result.model
            draft.fallback = result.fallback
            draft.attempts = result.attempts
            draft.cached = result.cached
            draft.cost = result.cost
            draft.cost_estimated = result.cost_estimated
            draft.usage = result.usage
            draft.warnings = warnings
            draft.elapsed = {
                "first_token": (
                    0.0
                    if result.cached
                    else (
                        round(result.first_token, 3)
                        if result.first_token is not None
                        else draft.elapsed.get("first_token")
                    )
                ),
                "total": round(
                    result.elapsed if result.elapsed is not None else (time.perf_counter() - started), 3
                ),
            }
            _append_event_locked(
                draft,
                "done",
                {
                    "text": draft.text,
                    "provider": draft.provider,
                    "model": draft.model,
                    "usage": draft.usage,
                    "elapsed": draft.elapsed,
                    "attempts": draft.attempts,
                    "fallback": draft.fallback,
                    "cached": draft.cached,
                    "cost": draft.cost,
                    "cost_estimated": draft.cost_estimated,
                    "warnings": draft.warnings,
                },
            )
        log.info(
            "draft.done",
            extra={
                "request_id": draft.http_request_id,
                "draft_id": draft.draft_id,
                "sample_id": draft.request_id,
                "client": draft.client,
                "provider": draft.provider,
                "model": draft.model,
                "prompt_version": draft.prompt_version,
                "attempts": draft.attempts,
                "fallback": draft.fallback,
                "cached": draft.cached,
                "cost": draft.cost,
                "cost_estimated": draft.cost_estimated,
                "duration_ms": round((draft.elapsed.get("total") or 0.0) * 1000, 1),
            },
        )
    except ProviderError as exc:
        total_s = round(time.perf_counter() - started, 3)
        with _changed:
            if exc.kind == "cancelled" or cancel_event.is_set() or draft.status == "cancelled":
                if draft.status != "cancelled":
                    draft.status = "cancelled"
                    _append_event_locked(draft, "cancelled", {})
                log.info(
                    "draft.cancelled",
                    extra={
                        "request_id": draft.http_request_id,
                        "draft_id": draft.draft_id,
                        "sample_id": draft.request_id,
                        "client": draft.client,
                        "duration_ms": round(total_s * 1000, 1),
                    },
                )
                return
            draft.status = "failed"
            draft.elapsed["total"] = total_s
            err_payload = {
                "kind": exc.kind,
                "message": exc.message,
                "retryable": exc.retryable,
                "request_id": draft.http_request_id or draft.draft_id,
            }
            draft.error = err_payload
            _append_event_locked(draft, "error", err_payload)
        log.error(
            "draft.failed",
            extra={
                "request_id": draft.http_request_id,
                "draft_id": draft.draft_id,
                "sample_id": draft.request_id,
                "client": draft.client,
                "kind": exc.kind,
                "detail": exc.detail,
                "attempts": draft.attempts,
                "duration_ms": round(total_s * 1000, 1),
            },
        )
    except Exception:
        total_s = round(time.perf_counter() - started, 3)
        log.exception(
            "draft.unhandled",
            extra={
                "request_id": draft.http_request_id,
                "draft_id": draft.draft_id,
                "sample_id": draft.request_id,
            },
        )
        with _changed:
            if draft.status in TERMINAL:
                return
            draft.status = "failed"
            draft.elapsed["total"] = total_s
            err_payload = {
                "kind": "unknown",
                "message": "Внутрішня помилка під час генерації.",
                "retryable": True,
                "request_id": draft.http_request_id or draft.draft_id,
            }
            draft.error = err_payload
            _append_event_locked(draft, "error", err_payload)


def start(sample: dict, client: str, *, fresh: bool = False) -> Draft:
    http_request_id = telemetry.request_id_var.get() or telemetry.new_request_id()
    draft = new_draft(sample["id"], client, http_request_id=http_request_id, fresh=fresh)
    log.info(
        "draft.created",
        extra={
            "request_id": http_request_id,
            "draft_id": draft.draft_id,
            "sample_id": sample["id"],
            "client": client,
            "fresh": fresh,
            "prompt_version": draft.prompt_version,
        },
    )
    with _lock:
        cancel_event = _cancel_events[draft.draft_id]
    ctx = contextvars.copy_context()
    _executor.submit(ctx.run, _run_job, draft, sample, cancel_event)
    return draft


def cancel(draft_id: str) -> Draft:
    http_request_id = telemetry.request_id_var.get()
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise DraftNotFoundError(draft_id)
        if draft.status in TERMINAL:
            raise DraftAlreadyFinishedError(draft.status)
        cancel_event = _cancel_events.get(draft_id)
        if cancel_event is not None:
            cancel_event.set()
        draft.status = "cancelled"
        _append_event_locked(draft, "cancelled", {})
    log.info(
        "draft.cancelled",
        extra={
            "request_id": http_request_id or draft.http_request_id,
            "draft_id": draft.draft_id,
            "sample_id": draft.request_id,
            "client": draft.client,
        },
    )
    return draft
