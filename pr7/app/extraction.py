"""Конвеєр обробки документа: від байтів файлу до рішення, що з ним робити.

Єдине місце, яке знає всі кроки послідовно: підготувати зображення
(`images.prepare`), вилучити поля (`llm.extract`), перевірити їх
правилами (`rules.check`) і вирішити долю документа. Учасники одне про
одного не знають: модуль зображень — про модель, модель — про правила,
правила — про веб-рівень.

Рішення про документ — одне з трьох:

* `auto` — дані можна передати в реєстр платежів без людини;
* `review` — дані є, але їх має переглянути людина: причини перелічено;
* `reject` — це не рахунок на оплату або з документа нічого не взяти.

Рішення ухвалює код за результатами перевірок, а не модель. Функції
нижче — заготовки:

* які перевірки мають бути пройдені для `auto` і чи всі проблеми
  однаково важкі: неправильна одиниця виміру і неправильний IBAN
  коштують по-різному;
* що робити з полем, якого модель не прочитала, і з полем, яке вона
  прочитала, але про яке сама сказала, що не впевнена;
* що вимірювати окремо: підготовку, вилучення, перевірки.
"""

from dataclasses import dataclass, field
from time import perf_counter

from . import images, llm
from .rules import Issue
from . import rules


@dataclass
class Result:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `decision` — `auto`, `review` або `reject`; `reasons` — чому саме так,
    словами для людини. `document` — поля, які повернула модель і які
    пройшли схему (або `None`, якщо до цього не дійшло). `issues` —
    проблеми, знайдені правилами. `image` — розміри до й після підготовки.
    `elapsed` — час за етапами, наприклад `{"prepare": 0.05,
    "extraction": 6.8, "checks": 0.001}`. `usage` — токени, якщо модель
    викликалась.
    """

    decision: str
    reasons: list[str] = field(default_factory=list)
    document: dict | None = None
    issues: list[Issue] = field(default_factory=list)
    image: dict = field(default_factory=dict)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    raw_response: str | None = None


def decide(document: dict, issues: list[Issue]) -> tuple[str, list[str]]:
    """Вирішити долю документа за вилученими полями й знайденими
    проблемами. Повертає рішення і його причини."""
    document_type = str(document.get("document_type") or "").casefold()
    if "рахунок" not in document_type and "invoice" not in document_type:
        return "reject", ["Документ не є рахунком на оплату."]

    useful_fields = (
        document.get("number"),
        document.get("date"),
        (document.get("supplier") or {}).get("name"),
        (document.get("buyer") or {}).get("name"),
        document.get("items"),
        document.get("total"),
    )
    if not any(value for value in useful_fields):
        return "reject", ["З документа не вдалося вилучити дані."]

    if not issues:
        return "auto", []
    reasons = list(dict.fromkeys(issue.message for issue in issues))
    return "review", reasons


def process(content: bytes) -> Result:
    """Обробити файл: підготувати → вилучити → перевірити → вирішити."""
    elapsed = {}
    started = perf_counter()
    image = images.prepare(content)
    elapsed["prepare"] = perf_counter() - started

    extraction_started = perf_counter()
    model_result = llm.extract(image)
    elapsed["extraction"] = perf_counter() - extraction_started

    checks_started = perf_counter()
    issues = rules.check(model_result["document"])
    decision, reasons = decide(model_result["document"], issues)
    elapsed["checks"] = perf_counter() - checks_started

    return Result(
        decision=decision,
        reasons=reasons,
        document=model_result["document"],
        issues=issues,
        image={"original": image.original, "sent": image.sent},
        model=model_result["model"],
        elapsed=elapsed,
        usage=model_result["usage"],
        raw_response=model_result["raw_response"],
    )
