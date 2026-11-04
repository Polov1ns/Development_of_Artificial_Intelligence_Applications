"""Сховище стану звернень: зберегти, прочитати, перелічити.

Стан живе поза памʼяттю процесу, бо звернення чекає на оператора
довше, ніж живе один процес застосунку. Модуль не знає ані про модель,
ані про магазин, ані про кроки workflow: він зберігає `Run` і
повертає його таким, яким зберіг.

Каталог — `RUNS_DIR` з `.env` (за замовчуванням `runs/` у папці
роботи). До репозиторію він не потрапляє: там тексти звернень клієнтів.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* у чому зберігати: JSON-файл на звернення чи SQLite (`sqlite3` зі
  стандартної бібліотеки) — і що це змінює для переліку за статусом;
* як записувати, щоб збій посередині запису не лишив зіпсованого файлу;
* як перетворити `Run` на JSON і назад, разом зі списком `Step`;
* що робити, якщо два запити одночасно змінюють те саме звернення —
  наприклад, оператор двічі натиснув «підтвердити». Чи це справа
  сховища, чи workflow?
"""

import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))


def save(run: Run) -> None:
    """Зберегти стан звернення, замінивши попередній."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{run.run_id}.json"
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=RUNS_DIR,
            prefix=f".{run.run_id}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(asdict(run), file, ensure_ascii=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load(run_id: str) -> Run | None:
    """Прочитати стан звернення; `None`, якщо такого немає."""
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        return None
    path = RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    data["steps"] = [Step(**step) for step in data.get("steps", [])]
    return Run(**data)


def list_runs(status: str | None = None) -> list[Run]:
    """Усі звернення, за потреби — лише з певним статусом; нові першими."""
    if not RUNS_DIR.exists():
        return []
    runs = [
        run for path in RUNS_DIR.glob("*.json") if (run := load(path.stem)) is not None
    ]
    if status is not None:
        runs = [run for run in runs if run.status == status]
    return sorted(runs, key=lambda run: run.created_at or "", reverse=True)


@contextmanager
def lock(name: str):
    """Ексклюзивне блокування між потоками й процесами."""
    lock_dir = RUNS_DIR / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{name}.lock"
    with lock_path.open("a+b") as file:
        file.seek(0, os.SEEK_END)
        if file.tell() == 0:
            file.write(b"\0")
            file.flush()
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)
