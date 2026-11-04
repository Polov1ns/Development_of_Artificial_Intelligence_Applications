"""Цикл помічника: від питання клієнта до відповіді, спертої на дані
магазину.

Єдине місце, яке знає послідовність: спитати модель з описами
інструментів (`llm.chat`), виконати виклики, які вона запропонувала
(`tools.call`), повернути їй результати і спитати ще раз — доки вона не
відповість текстом або доки не вичерпано обмеження. Учасники одне про
одного не знають: модель — про сервіс магазину, інструменти — про API
моделі, веб-рівень — ні про що з цього.
"""

from dataclasses import dataclass, field
import json
import os
import time

from dotenv import load_dotenv

from . import llm, tools

load_dotenv()

# Скільки разів можна звернутися до моделі за одне питання клієнта.
MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))


@dataclass
class ToolTrace:
    """Запис про один виклик інструмента — для сторінки й для перевірки."""

    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    """Результат циклу — те, з чим працює веб-рівень."""

    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, customer_id: str) -> Answer:
    """Відповісти клієнтові, за потреби викликаючи інструменти."""
    ctx = tools.Context(customer_id=customer_id)
    messages = llm.build_messages(question)
    tool_specs = tools.specs()

    rounds = 0
    total_model_time = 0.0
    total_tools_time = 0.0
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    traces: list[ToolTrace] = []
    stopped = "answer"
    final_text = ""

    while rounds < MAX_ROUNDS:
        rounds += 1
        chat_result = llm.chat(messages=messages, tools=tool_specs)
        total_model_time += chat_result["elapsed"]
        if chat_result["usage"]:
            total_usage["prompt_tokens"] += chat_result["usage"]["prompt_tokens"]
            total_usage["completion_tokens"] += chat_result["usage"][
                "completion_tokens"
            ]
            total_usage["total_tokens"] += chat_result["usage"]["total_tokens"]

        msg = chat_result["message"]
        messages.append(msg)

        tool_calls = msg.tool_calls or []
        if not tool_calls:
            final_text = msg.content or ""
            stopped = "answer"
            break

        # Якщо модель запропонувала виклики інструментів
        for call in tool_calls:
            call_name = call.function.name
            call_args = call.function.arguments

            t0 = time.perf_counter()
            tool_res = tools.call(name=call_name, raw_arguments=call_args, ctx=ctx)
            elapsed_call = time.perf_counter() - t0
            total_tools_time += elapsed_call

            traces.append(
                ToolTrace(
                    round=rounds,
                    name=call_name,
                    arguments=call_args,
                    status=tool_res.status,
                    reason=tool_res.reason,
                    result=tool_res.content,
                    elapsed=elapsed_call,
                )
            )

            content_str = (
                json.dumps(tool_res.content, ensure_ascii=False)
                if isinstance(tool_res.content, (dict, list))
                else str(tool_res.content if tool_res.content is not None else "")
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": content_str,
                }
            )

        if rounds >= MAX_ROUNDS:
            stopped = "limit"
            # При досягненні ліміту звертань просимо модель відповісти без виклику інструментів
            try:
                limit_chat = llm.chat(messages=messages, tools=None, tool_choice="none")
                total_model_time += limit_chat["elapsed"]
                if limit_chat["usage"]:
                    total_usage["prompt_tokens"] += limit_chat["usage"]["prompt_tokens"]
                    total_usage["completion_tokens"] += limit_chat["usage"][
                        "completion_tokens"
                    ]
                    total_usage["total_tokens"] += limit_chat["usage"]["total_tokens"]
                final_text = limit_chat["message"].content or ""
            except Exception:
                final_text = (
                    "Вичерпано ліміт звертань для обробки запиту. Будь ласка, уточніть запит "
                    "або зверніться до служби підтримки."
                )
            break

    return Answer(
        text=final_text,
        calls=traces,
        rounds=rounds,
        stopped=stopped,
        model=llm.MODEL,
        elapsed={
            "model": round(total_model_time, 3),
            "tools": round(total_tools_time, 4),
        },
        usage=total_usage,
    )
