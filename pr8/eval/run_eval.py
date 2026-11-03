"""Скрипт прогону оцінювання для ПР8."""

import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).parent
PR8_DIR = HERE.parent
sys.path.insert(0, str(PR8_DIR))

from shop import service
from app import assistant


def run_evaluation(output_filename: str):
    questions_path = HERE / "questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    
    output_path = HERE / output_filename
    results = []
    done_ids = set()
    if output_path.exists():
        try:
            results = json.loads(output_path.read_text(encoding="utf-8"))
            done_ids = {r["id"] for r in results}
            print(f"Знайдено попередній файл результатів: вже виконано {len(done_ids)} питань.")
        except Exception:
            results = []

    print(f"=== Запуск оцінювання на {len(questions)} питаннях -> {output_filename} ===")
    
    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        if qid in done_ids:
            continue

        cid = q["customer"]
        qtext = q["question"]
        print(f"[{idx}/{len(questions)}] {qid} ({cid}): {qtext[:50]}...")

        # Повертаємо стан магазину до початкового перед кожним питанням
        service.reset()

        t_start = time.perf_counter()
        try:
            ans = assistant.answer(qtext, cid)
        except Exception as exc:
            print(f"     ПОМИЛКА: {exc}")
            raise
        t_total = time.perf_counter() - t_start

        calls_data = []
        for call in ans.calls:
            calls_data.append({
                "round": call.round,
                "name": call.name,
                "arguments": call.arguments,
                "status": call.status,
                "reason": call.reason,
                "result": call.result,
                "elapsed": call.elapsed,
            })

        item = {
            "id": qid,
            "kind": q.get("kind"),
            "customer": cid,
            "question": qtext,
            "expect_tools": q.get("expect_tools"),
            "expect": q.get("expect"),
            "answer": ans.text,
            "calls": calls_data,
            "rounds": ans.rounds,
            "stopped": ans.stopped,
            "model": ans.model,
            "elapsed": ans.elapsed,
            "total_time": round(t_total, 3),
            "usage": ans.usage,
        }
        results.append(item)
        print(f"     -> rounds: {ans.rounds}, calls: {[c['name'] for c in calls_data]}, stopped: {ans.stopped}")

        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(2)

    print(f"Оцінювання завершено! Збережено {len(results)} відповідей у {output_path}\n")
    return results


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "results_baseline.json"
    run_evaluation(out_file)
