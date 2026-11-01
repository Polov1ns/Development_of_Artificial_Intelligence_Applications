"""Контракт відповіді моделі: які поля вона має повернути й як це
перевіряється.

Окремий модуль, як у ПР4 і ПР6: схема — домовленість між моделлю та
рештою застосунку, і від провайдера вона не залежить. `app/rules.py` і
`app/extraction.py` працюють лише з тим, що пройшло перевірку тут.

Набір полів задано (розділ 2 практичної роботи):

* тип документа — рахунок на оплату чи інший документ;
* номер рахунку, дата, строк дії (якщо є);
* постачальник: назва, код (ЄДРПОУ або РНОКПП), IBAN;
* покупець: назва, код;
* позиції: найменування, одиниця, кількість, ціна, сума;
* разом без ПДВ, ПДВ, усього до сплати.

Рішення — ваші:

* як назвати поля й що з них обовʼязкове в схемі;
* у якому вигляді повертати дату, суму, IBAN — як надруковано чи
  нормалізовано, і хто нормалізує: модель чи ваш код;
* як модель позначає значення, якого в документі немає, і значення,
  яке є, але не читається, — і чи це одне й те саме;
* чи просити від моделі щось понад задані поля (упевненість, фрагмент
  тексту, з якого взято значення) — і чи буде кому цим скористатися.

Описати схему можна JSON Schema вручну або pydantic-моделлю.
"""

import json
import math
import re
from datetime import date


_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def output_schema() -> dict:
    """Повернути JSON Schema відповіді моделі.

    Та сама схема передається моделі як опис очікуваного результату
    (через `response_format` або текстом в інструкції) і використовується
    для перевірки того, що повернулося.
    """
    nullable_string = {"type": ["string", "null"]}
    nullable_number = {"type": ["number", "null"]}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "document_type", "number", "date", "valid_until", "supplier",
            "buyer", "items", "total_without_vat", "vat", "total",
        ],
        "properties": {
            "document_type": {"type": "string"},
            "number": nullable_string,
            "date": nullable_string,
            "valid_until": nullable_string,
            "supplier": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "code", "iban"],
                "properties": {
                    "name": nullable_string,
                    "code": nullable_string,
                    "iban": nullable_string,
                },
            },
            "buyer": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "code"],
                "properties": {"name": nullable_string, "code": nullable_string},
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "unit", "quantity", "price", "amount"],
                    "properties": {
                        "name": nullable_string,
                        "unit": nullable_string,
                        "quantity": nullable_number,
                        "price": nullable_number,
                        "amount": nullable_number,
                    },
                },
            },
            "total_without_vat": nullable_number,
            "vat": nullable_number,
            "total": nullable_number,
        },
    }


def _validate_shape(value: object, schema: dict, path: str = "response") -> None:
    allowed = schema["type"]
    if not isinstance(allowed, list):
        allowed = [allowed]
    if value is None and "null" in allowed:
        return
    expected = [kind for kind in allowed if kind != "null"]
    if "object" in expected:
        if not isinstance(value, dict):
            raise ValueError(f"{path} має бути обʼєктом")
        for key in schema["required"]:
            if key not in value:
                raise ValueError(f"Відсутнє обовʼязкове поле {path}.{key}")
        extra = set(value) - set(schema["properties"])
        if extra:
            raise ValueError(f"Невідомі поля у {path}: {', '.join(sorted(extra))}")
        for key, child in schema["properties"].items():
            _validate_shape(value[key], child, f"{path}.{key}")
        return
    if "array" in expected:
        if not isinstance(value, list):
            raise ValueError(f"{path} має бути списком")
        for index, item in enumerate(value):
            _validate_shape(item, schema["items"], f"{path}.{index}")
        return
    if "string" in expected:
        if not isinstance(value, str):
            raise ValueError(f"{path} має бути рядком або null")
        return
    if "number" in expected:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path} має бути числом або null")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{path} має бути скінченним числом")
        return
    raise ValueError(f"Невідомий тип схеми для {path}")


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі й повернути дані, яким можна
    довіряти структурно.

    Якщо текст не є JSON або не проходить схему — підняти помилку з
    поясненням, що саме не так.

    Схема перевіряє форму: що сума — число, дата — дата, позиції — список.
    Чи сходиться сума з позиціями і чи існує такий IBAN — перевірка
    змісту, і її місце в `app/rules.py`.
    """
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Відповідь не є коректним JSON: {exc}") from exc
    _validate_shape(data, output_schema())

    for field in ("date", "valid_until"):
        value = data[field]
        if value is not None and (
            not _DATE_PATTERN.fullmatch(value)
            or _parse_date(value) is None
        ):
            raise ValueError(f"{field} має бути датою у форматі РРРР-ММ-ДД або null")
    if not data["document_type"].strip():
        raise ValueError("document_type не може бути порожнім")
    for section in ("supplier", "buyer"):
        for key, value in data[section].items():
            if value is not None and not value.strip():
                data[section][key] = None
    return data


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None
