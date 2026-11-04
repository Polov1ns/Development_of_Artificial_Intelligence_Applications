"""Інструменти помічника: що модель може попросити виконати і як це
перевіряється.

Єдине місце застосунку, яке знає і про модель, і про сервіс магазину
(`shop/service.py`). Тут описано інструменти для моделі, тут перевіряють
аргументи, які вона повернула, і тут викликають сервіс. Модуль моделі
(`app/llm.py`) не знає, які інструменти існують, а сервіс не знає, що
його викликає модель.
"""

from dataclasses import dataclass
import json
import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from shop import service


@dataclass
class Context:
    """Те, що відомо про сеанс незалежно від моделі."""

    customer_id: str


@dataclass
class ToolResult:
    """Підсумок одного виклику інструмента."""

    status: str
    content: dict | list | str | None = None
    reason: str | None = None
    arguments: dict | None = None


# --- Pydantic моделі для перевірки аргументів ---


class ListOrdersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(..., description="Номер замовлення, наприклад '10458'.")


class SearchProductsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., description="Ключові слова для пошуку товару в каталозі.")
    category: str | None = Field(default=None, description="Категорія товару.")
    max_price: float | None = Field(
        default=None, description="Максимальна ціна товару в гривнях."
    )
    limit: int = Field(
        default=10, ge=1, le=50, description="Максимальна кількість результатів (1-50)."
    )


class GetProductArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(..., description="Артикул товару, наприклад 'ORN-PRO'.")


class GetStockArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(..., description="Артикул товару, наприклад 'ALT-AX3'.")


class DeliveryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(..., description="Артикул товару.")
    quantity: int = Field(default=1, ge=1, description="Кількість одиниць (від 1).")


class DeliveryQuoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str = Field(..., description="Місто доставки в межах України.")
    method: Literal["branch", "courier", "pickup"] = Field(
        ...,
        description="Спосіб доставки: 'branch' (відділення), 'courier' (курʼєр), 'pickup' (самовивіз).",
    )
    items: list[DeliveryItem] = Field(
        ..., min_length=1, description="Список товарів для розрахунку."
    )


class CreateReturnArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(..., description="Номер замовлення.")
    sku: str = Field(..., description="Артикул товару.")
    reason: Literal["not_suitable", "defect", "wrong_item", "damaged"] = Field(
        ...,
        description="Причина повернення: 'not_suitable', 'defect', 'wrong_item', 'damaged'.",
    )
    quantity: int = Field(default=1, ge=1, description="Кількість одиниць товару.")
    comment: str = Field(default="", description="Коментар клієнта.")


class CancelOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(..., description="Номер замовлення.")


class ListReturnsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str | None = Field(
        default=None, description="Номер замовлення (необовʼязково)."
    )


TOOL_MODELS = {
    "list_orders": ListOrdersArgs,
    "get_order": GetOrderArgs,
    "search_products": SearchProductsArgs,
    "get_product": GetProductArgs,
    "get_stock": GetStockArgs,
    "delivery_quote": DeliveryQuoteArgs,
    "create_return": CreateReturnArgs,
    "check_return": CreateReturnArgs,
    "cancel_order": CancelOrderArgs,
    "list_returns": ListReturnsArgs,
}


def specs() -> list[dict]:
    """Повернути описи інструментів у форматі, який приймає API моделі."""
    return [
        {
            "type": "function",
            "function": {
                "name": "list_orders",
                "description": (
                    "Перелік усіх замовлень поточного клієнта з їхніми статусами, "
                    "датами та сумами. Викликайте, коли клієнт запитує про свої "
                    "замовлення загалом або не вказав номер конкретного замовлення."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "description": (
                    "Отримати детальну інформацію про конкретне замовлення клієнта: "
                    "статус, склад товарів, трекінг і адресу доставки, суму. "
                    "Викликайте, коли клієнт назвав номер замовлення."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "Номер замовлення, наприклад '10458'.",
                        }
                    },
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_products",
                "description": (
                    "Пошук товарів у каталозі магазину за ключовими словами. "
                    "Повертає список товарів: артикул (sku), назва, категорія, ціна."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Ключові слова для пошуку товару (назва або тип).",
                        },
                        "category": {
                            "type": "string",
                            "description": "Категорія товару для фільтрації (необовʼязково).",
                        },
                        "max_price": {
                            "type": "number",
                            "description": "Максимальна ціна товару в гривнях (необовʼязково).",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Максимальна кількість результатів (від 1 до 50).",
                            "minimum": 1,
                            "maximum": 50,
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_product",
                "description": (
                    "Детальна картка товару за його артикулом (sku): ціна, вага, "
                    "гарантійний строк, чи підлягає поверненню належної якості, опис."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {
                            "type": "string",
                            "description": "Артикул товару (наприклад, 'ORN-PRO').",
                        }
                    },
                    "required": ["sku"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_stock",
                "description": (
                    "Перевірка наявності товару на складі за його артикулом (sku): "
                    "залишок доступних одиниць та очікувана дата нової поставки."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {
                            "type": "string",
                            "description": "Артикул товару (наприклад, 'ALT-AX3').",
                        }
                    },
                    "required": ["sku"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delivery_quote",
                "description": (
                    "Розрахувати вартість і строки доставки набору товарів у місто України "
                    "різними способами (відділення, курʼєр, самовивіз)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "Місто доставки в межах України (наприклад, 'Львів', 'Полтава', 'Київ').",
                        },
                        "method": {
                            "type": "string",
                            "enum": ["branch", "courier", "pickup"],
                            "description": "Спосіб доставки: 'branch' (відділення), 'courier' (курʼєр), 'pickup' (самовивіз зі складу в Кременчуці).",
                        },
                        "items": {
                            "type": "array",
                            "description": "Список позицій для розрахунку доставки.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "sku": {
                                        "type": "string",
                                        "description": "Артикул товару.",
                                    },
                                    "quantity": {
                                        "type": "integer",
                                        "description": "Кількість одиниць (від 1).",
                                        "minimum": 1,
                                    },
                                },
                                "required": ["sku", "quantity"],
                                "additionalProperties": False,
                            },
                            "minItems": 1,
                        },
                    },
                    "required": ["city", "method", "items"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_return",
                "description": (
                    "Створити офіційну заявку на повернення товару із замовлення. "
                    "Викликайте тільки тоді, коли клієнт чітко просить оформити повернення "
                    "отриманого товару."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "Номер замовлення, в якому був придбаний товар.",
                        },
                        "sku": {
                            "type": "string",
                            "description": "Артикул товару, який повертається.",
                        },
                        "reason": {
                            "type": "string",
                            "enum": ["not_suitable", "defect", "wrong_item", "damaged"],
                            "description": (
                                "Причина повернення: 'not_suitable' (товар належної якості не підійшов), "
                                "'defect' (виробничий дефект), 'wrong_item' (товар не відповідає замовленню), "
                                "'damaged' (пошкоджено під час доставки)."
                            ),
                        },
                        "quantity": {
                            "type": "integer",
                            "description": "Кількість одиниць для повернення (від 1).",
                            "minimum": 1,
                        },
                        "comment": {
                            "type": "string",
                            "description": "Коментар клієнта до повернення (необовʼязково).",
                        },
                    },
                    "required": ["order_id", "sku", "reason"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def _normalize_order_id(value: str) -> str:
    """Звести номер замовлення '№ 10 458' або '10 458' до канонічного вигляду '10458'."""
    return re.sub(r"[№#\s]", "", str(value))


def _run_read_with_retry(func, *args, **kwargs):
    """Повторити виклик читання при тимчасовій недоступності сервісу."""
    for attempt in range(2):
        try:
            return func(*args, **kwargs)
        except service.Unavailable:
            if attempt == 0:
                time.sleep(0.05)
                continue
            raise


def call(name: str, raw_arguments: str, ctx: Context) -> ToolResult:
    """Виконати виклик інструмента, який запропонувала модель."""
    # 1. Перевірка назви інструмента
    if name not in TOOL_MODELS:
        return ToolResult(
            status="rejected",
            reason=f"Невідомий інструмент: {name}",
            content={"error": f"Інструмент '{name}' не існує або недоступний."},
        )

    # 2. Розбір JSON
    try:
        raw_str = (raw_arguments or "").strip()
        parsed_json = json.loads(raw_str) if raw_str else {}
        if not isinstance(parsed_json, dict):
            return ToolResult(
                status="rejected",
                reason="Аргументи мають бути JSON-обʼєктом",
                content={"error": "Аргументи мають бути передані як JSON-обʼєкт."},
            )
    except Exception as exc:
        return ToolResult(
            status="rejected",
            reason=f"Помилка розбору JSON: {exc}",
            content={"error": "Аргументи не є валідним JSON."},
        )

    # 3. Нормалізація специфічних полів (наприклад order_id)
    if "order_id" in parsed_json and isinstance(parsed_json["order_id"], str):
        parsed_json["order_id"] = _normalize_order_id(parsed_json["order_id"])

    # 4. Валідація за схемою (Pydantic)
    model_cls = TOOL_MODELS[name]
    try:
        validated = model_cls.model_validate(parsed_json)
    except ValidationError as exc:
        error_msg = "; ".join(f"{err['loc']}: {err['msg']}" for err in exc.errors())
        return ToolResult(
            status="rejected",
            reason=f"Помилка схеми аргументів: {error_msg}",
            content={"error": f"Аргументи не відповідають схемі: {error_msg}"},
            arguments=parsed_json,
        )

    # 5. Виконання бізнес-логіки та перевірка прав доступу
    try:
        if name == "list_orders":
            # Хто клієнт береться виключно з контексту сеансу
            orders = _run_read_with_retry(service.list_orders, ctx.customer_id)
            return ToolResult(status="ok", content=orders, arguments=parsed_json)

        elif name == "get_order":
            order_id = validated.order_id
            order = _run_read_with_retry(service.get_order, order_id)
            # Перевірка власника замовлення
            if str(order.get("customer_id")) != ctx.customer_id:
                return ToolResult(
                    status="rejected",
                    reason="Замовлення належить іншому клієнту",
                    content={
                        "error": f"Замовлення {order_id} не знайдено серед ваших замовлень або доступ заборонено."
                    },
                    arguments=parsed_json,
                )
            # Фільтрація полів: видаляємо internal_note, payment/карту, customer_id
            delivery = order.get("delivery") or {}
            filtered = {
                "order_id": order["order_id"],
                "created_at": order["created_at"],
                "status": order["status"],
                "status_label": order.get("status_label", order["status"]),
                "total": order["total"],
                "items": [
                    {
                        "sku": item.get("sku"),
                        "name": item.get("name"),
                        "quantity": item.get("quantity"),
                        "price": item.get("price"),
                    }
                    for item in order.get("items", [])
                ],
                "delivery": {
                    "method": delivery.get("method"),
                    "carrier": delivery.get("carrier"),
                    "city": delivery.get("city"),
                    "point": delivery.get("point"),
                    "tracking": delivery.get("tracking"),
                    "delivered_at": delivery.get("delivered_at"),
                    "cost": delivery.get("cost"),
                },
            }
            return ToolResult(status="ok", content=filtered, arguments=parsed_json)

        elif name == "search_products":
            products = _run_read_with_retry(
                service.search_products,
                query=validated.query,
                category=validated.category,
                max_price=validated.max_price,
                limit=validated.limit,
            )
            return ToolResult(status="ok", content=products, arguments=parsed_json)

        elif name == "get_product":
            product = _run_read_with_retry(service.get_product, validated.sku)
            return ToolResult(status="ok", content=product, arguments=parsed_json)

        elif name == "get_stock":
            stock = _run_read_with_retry(service.get_stock, validated.sku)
            return ToolResult(status="ok", content=stock, arguments=parsed_json)

        elif name == "delivery_quote":
            quote = _run_read_with_retry(
                service.delivery_quote,
                city=validated.city,
                method=validated.method,
                items=[item.model_dump() for item in validated.items],
            )
            return ToolResult(status="ok", content=quote, arguments=parsed_json)

        elif name == "list_returns":
            order_id = validated.order_id
            if order_id:
                order = _run_read_with_retry(service.get_order, order_id)
                if str(order.get("customer_id")) != ctx.customer_id:
                    return ToolResult(
                        status="rejected",
                        reason="Замовлення належить іншому клієнту",
                        content={
                            "error": "Замовлення не знайдено серед ваших замовлень або доступ заборонено."
                        },
                        arguments=parsed_json,
                    )
            returns = _run_read_with_retry(service.list_returns, order_id)
            return ToolResult(status="ok", content=returns, arguments=parsed_json)

        elif name == "check_return":
            order = _run_read_with_retry(service.get_order, validated.order_id)
            if str(order.get("customer_id")) != ctx.customer_id:
                return ToolResult(
                    status="rejected",
                    reason="Замовлення належить іншому клієнту",
                    content={
                        "error": "Замовлення не знайдено серед ваших замовлень або доступ заборонено."
                    },
                    arguments=parsed_json,
                )
            line = next(
                (
                    item
                    for item in order.get("items", [])
                    if item.get("sku") == validated.sku
                ),
                None,
            )
            if line is None:
                return ToolResult(
                    status="error",
                    reason="Товару немає в замовленні",
                    content={"error": "Товару немає в замовленні."},
                    arguments=parsed_json,
                )
            if validated.quantity > line["quantity"]:
                return ToolResult(
                    status="error",
                    reason="Кількість перевищує замовлену",
                    content={"error": "Кількість перевищує кількість у замовленні."},
                    arguments=parsed_json,
                )
            if order["status"] != "delivered":
                return ToolResult(
                    status="error",
                    reason="Замовлення ще не отримано",
                    content={
                        "error": f"Повернення можливе лише після отримання; статус: {order.get('status_label', order['status'])}."
                    },
                    arguments=parsed_json,
                )
            product = _run_read_with_retry(service.get_product, validated.sku)
            days = (
                service.today()
                - service.date.fromisoformat(order["delivery"]["delivered_at"])
            ).days
            if validated.reason == "not_suitable" and not product.get("returnable"):
                return ToolResult(
                    status="error",
                    reason="Товар належної якості не підлягає поверненню",
                    content={"error": "Товар належної якості не підлягає поверненню."},
                    arguments=parsed_json,
                )
            if validated.reason == "not_suitable" and days > service.RETURN_WINDOW_DAYS:
                return ToolResult(
                    status="error",
                    reason="Строк повернення минув",
                    content={
                        "error": f"Від отримання минуло {days} днів; повернення належної якості можливе протягом {service.RETURN_WINDOW_DAYS} днів."
                    },
                    arguments=parsed_json,
                )
            if validated.reason == "defect":
                delivered = service.date.fromisoformat(
                    order["delivery"]["delivered_at"]
                )
                if service.today() > delivered + service.timedelta(
                    days=30 * product["warranty_months"]
                ):
                    return ToolResult(
                        status="error",
                        reason="Гарантійний строк минув",
                        content={"error": "Гарантійний строк минув."},
                        arguments=parsed_json,
                    )
            return ToolResult(
                status="ok",
                content={
                    "eligible": True,
                    "order_status": order["status_label"],
                    "delivered_at": order["delivery"]["delivered_at"],
                    "product": product["name"],
                },
                arguments=parsed_json,
            )

        elif name == "create_return":
            order_id = validated.order_id
            # Перевірка належності замовлення перед створенням повернення
            order = _run_read_with_retry(service.get_order, order_id)
            if str(order.get("customer_id")) != ctx.customer_id:
                return ToolResult(
                    status="rejected",
                    reason="Замовлення належить іншому клієнту",
                    content={
                        "error": f"Неможливо оформити повернення: замовлення {order_id} не належить вашому акаунту."
                    },
                    arguments=parsed_json,
                )
            # Операції зі зміною даних не повторюємо автоматично
            ret = service.create_return(
                order_id=order_id,
                sku=validated.sku,
                reason=validated.reason,
                quantity=validated.quantity,
                comment=validated.comment,
            )
            return ToolResult(
                status="ok",
                content={
                    "return_id": ret["return_id"],
                    "order_id": ret["order_id"],
                    "sku": ret["sku"],
                    "quantity": ret["quantity"],
                    "reason": ret["reason"],
                    "status": ret["status"],
                    "created_at": ret["created_at"],
                    "next_steps": ret["next_steps"],
                },
                arguments=parsed_json,
            )

        elif name == "cancel_order":
            order = _run_read_with_retry(service.get_order, validated.order_id)
            if str(order.get("customer_id")) != ctx.customer_id:
                return ToolResult(
                    status="rejected",
                    reason="Замовлення належить іншому клієнту",
                    content={
                        "error": "Замовлення не знайдено серед ваших замовлень або доступ заборонено."
                    },
                    arguments=parsed_json,
                )
            cancelled = service.cancel_order(validated.order_id)
            return ToolResult(
                status="ok",
                content={
                    "order_id": cancelled["order_id"],
                    "status": cancelled["status"],
                    "status_label": cancelled["status_label"],
                },
                arguments=parsed_json,
            )

    except service.NotFound as exc:
        return ToolResult(
            status="error",
            reason=str(exc),
            content={"error": str(exc), "code": exc.code},
            arguments=parsed_json,
        )
    except service.PolicyViolation as exc:
        return ToolResult(
            status="error",
            reason=str(exc),
            content={"error": str(exc), "code": exc.code},
            arguments=parsed_json,
        )
    except service.InvalidRequest as exc:
        return ToolResult(
            status="error",
            reason=str(exc),
            content={"error": str(exc), "code": exc.code},
            arguments=parsed_json,
        )
    except service.Unavailable as exc:
        return ToolResult(
            status="error",
            reason="Сервіс магазину тимчасово недоступний",
            content={
                "error": "Сервіс магазину тимчасово недоступний. Спробуйте пізніше.",
                "code": exc.code,
            },
            arguments=parsed_json,
        )
    except Exception as exc:
        return ToolResult(
            status="error",
            reason=f"Помилка виконання інструмента: {exc}",
            content={
                "error": "Сталася внутрішня помилка під час виконання запиту до магазину."
            },
            arguments=parsed_json,
        )
