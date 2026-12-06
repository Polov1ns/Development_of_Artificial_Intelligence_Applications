"""Денний ліміт витрат: скільки застосунок може витратити за добу."""

import datetime
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DAILY_USD = float(os.getenv("BUDGET_DAILY_USD", "1.00"))
WARN_AT = float(os.getenv("BUDGET_WARN_AT", "0.8"))
BUDGET_FILE = os.getenv("BUDGET_FILE", "state/budget.json")

log = logging.getLogger("app.budget")
_lock = threading.Lock()


class BudgetExceeded(Exception):
    """Денний ліміт вичерпано. `spent`, `limit` — у доларах; `resets_at` —
    коли ліміт відновиться, у форматі ISO."""

    def __init__(self, spent: float, limit: float, resets_at: str) -> None:
        super().__init__(
            f"денний ліміт витрат {limit:.2f} $ вичерпано (витрачено {spent:.4f} $); "
            f"відновиться {resets_at}"
        )
        self.spent = spent
        self.limit = limit
        self.resets_at = resets_at


def settings() -> dict:
    """Чинні налаштування — для сторінки."""
    return {"daily_usd": DAILY_USD, "warn_at": WARN_AT, "file": BUDGET_FILE}


def _today_and_reset() -> tuple[str, str]:
    now = datetime.datetime.now().astimezone()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + datetime.timedelta(days=1)
    return now.date().isoformat(), midnight.isoformat(timespec="seconds")


def _load_unlocked(today: str) -> dict:
    path = Path(BUDGET_FILE) if BUDGET_FILE else None
    if path and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("day") == today:
                return {
                    "day": today,
                    "spent": float(data.get("spent") or 0.0),
                    "warned": bool(data.get("warned", False)),
                }
        except (OSError, ValueError):
            pass
    return {"day": today, "spent": 0.0, "warned": False}


def _save_unlocked(state: dict) -> None:
    if not BUDGET_FILE:
        return
    path = Path(BUDGET_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".budget-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def check(expected_cost: float | None = None) -> None:
    """Переконатися, що платний виклик ще дозволений; інакше підняти `BudgetExceeded`."""
    today, resets_at = _today_and_reset()
    with _lock:
        state = _load_unlocked(today)
        spent = state["spent"]
        if DAILY_USD <= 0 or spent >= DAILY_USD:
            raise BudgetExceeded(spent, DAILY_USD, resets_at)
        if expected_cost is not None and spent + expected_cost > DAILY_USD:
            raise BudgetExceeded(spent, DAILY_USD, resets_at)


def record(cost: float | None) -> None:
    """Зарахувати вартість виконаного звертання до витрат дня."""
    if cost is None or cost <= 0:
        return
    today, _ = _today_and_reset()
    with _lock:
        state = _load_unlocked(today)
        state["spent"] = round(state["spent"] + cost, 6)
        if DAILY_USD > 0 and state["spent"] >= DAILY_USD * WARN_AT and not state["warned"]:
            state["warned"] = True
            log.warning(
                "budget.warning",
                extra={
                    "day": today,
                    "spent": state["spent"],
                    "limit": DAILY_USD,
                    "warn_at": WARN_AT,
                    "ratio": round(state["spent"] / DAILY_USD, 4),
                },
            )
        _save_unlocked(state)


def status() -> dict:
    """Стан для `GET /api/usage` і сторінки."""
    today, resets_at = _today_and_reset()
    with _lock:
        state = _load_unlocked(today)
        spent = round(state["spent"], 6)
        remaining = round(max(0.0, DAILY_USD - spent), 6)
        warning = DAILY_USD > 0 and spent >= DAILY_USD * WARN_AT
        exceeded = spent >= DAILY_USD
        return {
            "day": today,
            "spent": spent,
            "limit": DAILY_USD,
            "remaining": remaining,
            "warning": warning,
            "exceeded": exceeded,
            "resets_at": resets_at,
        }
