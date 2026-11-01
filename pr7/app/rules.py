"""Програмні правила: перевірка змісту вилучених даних.

Схема (`app/schema.py`) каже, що IBAN — рядок, а сума — число. Чи це
справжній IBAN і чи сходиться сума з позиціями, схема не знає. Це знає
документ: у рахунку багато надлишковості — контрольні розряди в кодах,
підсумки, що мають дорівнювати сумі рядків, ПДВ, що має дорівнювати
п'ятій частині. Модель, яка прочитала 8 замість 3, цю надлишковість
порушує, і код це бачить. Правила тут не знають ні про модель, ні про
веб-рівень: на вході — перевірений за схемою словник, на виході — перелік
знайдених проблем.

Набір правил задано (розділ 2 практичної роботи):

* IBAN: формат і контрольне число за ISO 13616 (залишок mod 97);
* код постачальника й покупця: 8 цифр ЄДРПОУ з контрольним розрядом
  або 10 цифр РНОКПП;
* арифметика: кількість × ціна = сума в кожному рядку; сума рядків =
  разом без ПДВ; ПДВ = 20 % (або нуль для неплатника); разом + ПДВ =
  до сплати — з допуском на округлення, який ви оберете й обґрунтуєте;
* дати: існують, не з майбутнього, строк дії не раніше дати рахунку;
* покупець — ваша компанія (`reference/company.json`);
* постачальник відомий, і IBAN збігається з довідником
  (`reference/suppliers.json`);
* обовʼязкові поля присутні.

Рішення — ваші: які правила дають помилку, а які — попередження; чи
перевіряти правило, якщо потрібного поля немає; як рахувати гроші, щоб
0,1 + 0,2 не дало 0,30000000000000004.
"""

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
import re
import unicodedata

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"


@dataclass
class Issue:
    """Проблема, знайдена правилом.

    `field` — шлях до поля, наприклад `supplier.iban` чи `items.1.amount`
    (другий рядок: індекс — з нуля); сторінка підсвічує поле з таким
    шляхом. `rule` — коротка назва
    правила. `message` — пояснення для людини, яка перевірятиме документ.
    `severity` — `error` або `warning`; що з цього випливає для рішення,
    вирішує `app/extraction.py`.
    """

    field: str
    rule: str
    message: str
    severity: str = "error"


def load_reference() -> tuple[dict, list[dict]]:
    """Прочитати реквізити своєї компанії й довідник постачальників."""
    company = json.loads((REFERENCE_DIR / "company.json").read_text(encoding="utf-8"))
    suppliers = json.loads((REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8"))
    return company, suppliers


def check(document: dict) -> list[Issue]:
    """Застосувати правила до вилученого документа.

    Порожній перелік означає, що правила нічого не знайшли, — а не що
    документ прочитано правильно. Різниця між цими двома речами і є
    предметом перевірки на наборі зразків.
    """
    issues = []

    def add(field: str, rule: str, message: str, severity: str = "error") -> None:
        issues.append(Issue(field, rule, message, severity))

    def present(value: object) -> bool:
        return value is not None and (not isinstance(value, str) or bool(value.strip()))

    required = [
        ("number", document.get("number")),
        ("date", document.get("date")),
        ("supplier.name", document.get("supplier", {}).get("name")),
        ("supplier.code", document.get("supplier", {}).get("code")),
        ("supplier.iban", document.get("supplier", {}).get("iban")),
        ("buyer.name", document.get("buyer", {}).get("name")),
        ("buyer.code", document.get("buyer", {}).get("code")),
        ("items", document.get("items") if document.get("items") else None),
        ("total_without_vat", document.get("total_without_vat")),
        ("vat", document.get("vat")),
        ("total", document.get("total")),
    ]
    for field, value in required:
        if not present(value):
            add(field, "missing_required", f"Обовʼязкове поле «{field}» відсутнє.")
    for index, item in enumerate(document.get("items") or []):
        for key in ("name", "unit", "quantity", "price", "amount"):
            if not present(item.get(key)):
                add(f"items.{index}.{key}", "missing_required",
                    f"Обовʼязкове поле «items.{index}.{key}» відсутнє.")

    doc_type = str(document.get("document_type") or "").strip().casefold()
    is_invoice = "рахунок" in doc_type or "invoice" in doc_type
    if not is_invoice:
        add("document_type", "document_type",
            "Документ не визначено як рахунок на оплату.")

    company, suppliers = load_reference()

    def normalize_text(value: object) -> str:
        text = unicodedata.normalize("NFKC", str(value or "")).casefold()
        text = text.translate(str.maketrans("", "", "'’ʼʻ`"))
        return "".join(char for char in text if char.isalnum())

    def normalize_code(value: object) -> str:
        return re.sub(r"\D", "", str(value or ""))

    def normalize_iban(value: object) -> str:
        return re.sub(r"\s+", "", str(value or "")).upper()

    def decimal_value(value: object) -> Decimal | None:
        if value is None:
            return None
        try:
            result = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None
        return result if result.is_finite() else None

    def valid_iban(value: str) -> bool:
        if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", value):
            return False
        if len(value) != 29 or not value.startswith("UA"):
            return False
        rearranged = value[4:] + value[:4]
        remainder = 0
        for char in rearranged:
            expanded = str(ord(char) - 55) if char.isalpha() else char
            for digit in expanded:
                remainder = (remainder * 10 + int(digit)) % 97
        return remainder == 1

    def valid_code(value: str) -> bool:
        if len(value) == 8 and value.isdigit():
            digits = [int(digit) for digit in value]
            check_digit = sum(digit * weight for digit, weight in zip(digits[:7], range(1, 8))) % 11
            if check_digit == 10:
                check_digit = sum(digit * weight for digit, weight in zip(digits[:7], range(7, 0, -1))) % 11
            return check_digit % 10 == digits[7]
        if len(value) == 10 and value.isdigit():
            weights = (-1, 5, 7, 9, 4, 6, 10, 5, 7)
            check_digit = sum(int(digit) * weight for digit, weight in zip(value[:9], weights)) % 11
            return check_digit % 10 == int(value[9])
        return False

    supplier = document.get("supplier") or {}
    supplier_code = normalize_code(supplier.get("code"))
    supplier_name = normalize_text(supplier.get("name"))
    supplier_iban = normalize_iban(supplier.get("iban"))
    if present(supplier.get("code")) and not valid_code(supplier_code):
        add("supplier.code", "code_checksum", "Код постачальника має некоректний формат або контрольний розряд.")
    if present(supplier.get("iban")) and not valid_iban(supplier_iban):
        add("supplier.iban", "iban_checksum", "IBAN постачальника має некоректний формат або контрольне число.")

    buyer = document.get("buyer") or {}
    buyer_code = normalize_code(buyer.get("code"))
    if present(buyer.get("code")) and not valid_code(buyer_code):
        add("buyer.code", "code_checksum", "Код покупця має некоректний формат або контрольний розряд.")
    if present(buyer.get("name")) and normalize_text(buyer.get("name")) != normalize_text(company["name"]):
        add("buyer.name", "buyer", "Покупець не збігається з компанією «Сузірʼя».")
    if present(buyer.get("code")) and buyer_code != normalize_code(company["code"]):
        add("buyer.code", "buyer", "Код покупця не збігається з компанією «Сузірʼя».")

    matched_supplier = next(
        (
            item for item in suppliers
            if (supplier_code and normalize_code(item["code"]) == supplier_code)
            or (supplier_name and normalize_text(item["name"]) == supplier_name)
        ),
        None,
    )
    if supplier_name and matched_supplier is None:
        add("supplier.name", "supplier_registry", "Постачальника немає у довіднику.")
    if matched_supplier and supplier_name:
        if supplier_name != normalize_text(matched_supplier["name"]):
            add("supplier.name", "supplier_registry", "Назва постачальника не збігається з довідником.")
    if matched_supplier and present(supplier.get("code")):
        if supplier_code != normalize_code(matched_supplier["code"]):
            add("supplier.code", "supplier_registry", "Код постачальника не збігається з довідником.")
    if matched_supplier and present(supplier.get("iban")):
        if supplier_iban != normalize_iban(matched_supplier["iban"]):
            add("supplier.iban", "iban_registry", "IBAN постачальника не збігається з довідником.")

    invoice_date = None
    if present(document.get("date")):
        try:
            invoice_date = date.fromisoformat(document["date"])
            if invoice_date > date.today():
                add("date", "date", "Дата рахунку не може бути в майбутньому.")
        except (TypeError, ValueError):
            add("date", "date", "Дата рахунку некоректна.")
    if present(document.get("valid_until")):
        try:
            valid_until = date.fromisoformat(document["valid_until"])
            if valid_until > date.today():
                add("valid_until", "date", "Строк дії рахунку не може бути в майбутньому.")
            if invoice_date and valid_until < invoice_date:
                add("valid_until", "date", "Строк дії не може бути раніше дати рахунку.")
        except (TypeError, ValueError):
            add("valid_until", "date", "Строк дії рахунку некоректний.")

    tolerance = Decimal("0.01")
    for index, item in enumerate(document.get("items") or []):
        quantity = decimal_value(item.get("quantity"))
        price = decimal_value(item.get("price"))
        amount = decimal_value(item.get("amount"))
        if quantity is not None and price is not None and amount is not None:
            expected_amount = (quantity * price).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if abs(expected_amount - amount) > tolerance:
                add(f"items.{index}.amount", "arithmetic_line",
                    f"Сума позиції не дорівнює кількості × ціні ({expected_amount:.2f}).")

    amounts = [decimal_value(item.get("amount")) for item in document.get("items") or []]
    total_without_vat = decimal_value(document.get("total_without_vat"))
    vat = decimal_value(document.get("vat"))
    total = decimal_value(document.get("total"))
    if total_without_vat is not None and all(amount is not None for amount in amounts) and amounts:
        lines_total = sum(amounts, Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if abs(lines_total - total_without_vat) > tolerance:
            add("total_without_vat", "arithmetic_total",
                f"Підсумок без ПДВ не дорівнює сумі позицій ({lines_total:.2f}).")
    if total_without_vat is not None and vat is not None and total is not None:
        if abs(total_without_vat + vat - total) > tolerance:
            add("total", "arithmetic_total", "Загальна сума не дорівнює підсумку без ПДВ плюс ПДВ.")
        if matched_supplier:
            is_vat_payer = bool(matched_supplier.get("vat_payer"))
            expected_vat = (
                (total_without_vat * Decimal("0.20")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                if is_vat_payer else Decimal("0.00")
            )
            if abs(vat - expected_vat) > tolerance:
                add("vat", "vat_rate", "Сума ПДВ не відповідає статусу платника постачальника.")
    return issues
