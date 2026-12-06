import json
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Iterator
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import jobs, limits, samples
from . import gateway

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("pr10.web")

app = FastAPI(title="Помічник оператора — ПР10")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class DraftIn(BaseModel):
    request_id: str
    client: str = "anonymous"


def _error_response(
    status_code: int,
    kind: str,
    message: str,
    *,
    retryable: bool = False,
    request_id: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = {
        "kind": kind,
        "message": message,
        "retryable": retryable,
        "request_id": request_id or uuid.uuid4().hex[:8],
    }
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def draft_to_dict(draft: jobs.Draft) -> dict:
    data = asdict(draft)
    data["events"] = len(draft.events)
    return data


@app.exception_handler(Exception)
def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    req_id = uuid.uuid4().hex[:8]
    logger.exception("Unhandled web error request_id=%s", req_id, exc_info=exc)
    return _error_response(
        500,
        "internal_error",
        "Внутрішня помилка сервера.",
        retryable=False,
        request_id=req_id,
    )


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn):
    sample = samples.get(payload.request_id)
    if sample is None:
        return _error_response(
            400,
            "bad_request",
            "Невідоме звернення. Оберіть звернення зі списку.",
            retryable=False,
        )
    try:
        limits.acquire(payload.client)
    except limits.RateLimited as exc:
        retry_seconds = max(1, math.ceil(exc.retry_after))
        return _error_response(
            429,
            "rate_limit",
            f"Забагато замовлень. Спробуйте ще раз через {retry_seconds} с.",
            retryable=True,
            headers={"Retry-After": str(retry_seconds)},
        )
    return draft_to_dict(jobs.start(sample, payload.client))


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    return [draft_to_dict(d) for d in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str):
    draft = jobs.get(draft_id)
    if draft is None:
        return _error_response(
            404,
            "not_found",
            "Чернетку не знайдено.",
            retryable=False,
            request_id=draft_id,
        )
    return draft_to_dict(draft)


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request):
    if jobs.get(draft_id) is None:
        return _error_response(
            404,
            "not_found",
            "Чернетку не знайдено.",
            retryable=False,
            request_id=draft_id,
        )
    try:
        since = int(request.headers.get("last-event-id") or 0)
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str):
    try:
        draft = jobs.cancel(draft_id)
    except jobs.DraftNotFoundError:
        return _error_response(
            404,
            "not_found",
            "Чернетку не знайдено.",
            retryable=False,
            request_id=draft_id,
        )
    except jobs.DraftAlreadyFinishedError as exc:
        return _error_response(
            409,
            "conflict",
            f"Чернетку не можна скасувати: вона вже у стані «{exc.status}».",
            retryable=False,
            request_id=draft_id,
        )
    return draft_to_dict(draft)
