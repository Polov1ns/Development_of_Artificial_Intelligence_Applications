"""Аналіз журналу: повільні, невдалі й повторні виклики, витрати, кеш.

Запуск із папки pr11:

    python eval/analyze.py                       # logs/app.jsonl, усі розділи
    python eval/analyze.py logs/app.jsonl --since 2026-10-23 --section slow

Читання файлу, відбір за датою і допоміжні функції готові. Розділи
звіту — заготовки: поля, за якими вони працюють, — ваші, бо назви
подій і полів ви обрали, коли писали записи в шлюзі й фонових задачах.
`summary` працює на будь-якому журналі й показує, що в ньому взагалі є.

Орієнтир для кожного розділу — питання, на яке він відповідає; воно в
докстрінгу. Відповідь — числа й кілька рядків журналу, а не переказ.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path, since: str | None = None) -> list[dict]:
    """Прочитати JSON lines. Рядки, які не розбираються, рахуються й
    пропускаються; `since` — дата або час у форматі ISO, від якого брати
    записи (порівнюється з полем `ts` як рядок)."""
    records: list[dict] = []
    broken = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                broken += 1
                continue
            if since and str(record.get("ts", "")) < since:
                continue
            records.append(record)
    if broken:
        print(f"(пропущено рядків, що не розбираються: {broken})", file=sys.stderr)
    return records


def percentile(values: list[float], p: float) -> float | None:
    """p-й процентиль (0 ≤ p ≤ 1) за найближчим рангом; `None` для
    порожнього списку."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    """Згрупувати записи за значенням поля."""
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def summary(records: list[dict]) -> None:
    """Що взагалі є в журналі: скільки записів, за який час, яких подій і
    рівнів скільки. Працює на будь-якому журналі."""
    if not records:
        print("записів немає")
        return
    stamps = [r.get("ts", "") for r in records]
    print(f"записів: {len(records)}; від {min(stamps)} до {max(stamps)}")
    print("рівні:", dict(Counter(r.get("level") for r in records)))
    print("події:")
    for event, count in Counter(r.get("event") for r in records).most_common():
        print(f"  {count:>6}  {event}")


def slow(records: list[dict]) -> None:
    """Які виклики найповільніші й що таке «повільно» в цих числах?

    Розподіл тривалості звертань до провайдера (медіана, p95, максимум),
    а не середнє; десятка найдовших із ідентифікаторами, провайдером,
    моделлю, спробою; де пройшов час — у черзі, до першого фрагмента чи
    в генерації; розріз за провайдером і годиною.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt" and isinstance(r.get("duration_ms"), (int, float))]
    if not attempts:
        print("немає записів llm.attempt")
        return

    durations = [float(r["duration_ms"]) for r in attempts]
    queues = [float(r["queue_wait_ms"]) for r in attempts if isinstance(r.get("queue_wait_ms"), (int, float))]
    ttfts = [float(r["first_token_ms"]) for r in attempts if isinstance(r.get("first_token_ms"), (int, float))]
    gens = [
        max(0.0, float(r["duration_ms"]) - float(r["first_token_ms"]))
        for r in attempts
        if isinstance(r.get("first_token_ms"), (int, float))
    ]

    print(
        f"викликів провайдера: {len(attempts)}; тривалість мс: "
        f"p50={percentile(durations, 0.5):.1f}, p95={percentile(durations, 0.95):.1f}, max={max(durations):.1f}"
    )
    if queues:
        print(f"черга мс: p50={percentile(queues, 0.5):.1f}, p95={percentile(queues, 0.95):.1f}, max={max(queues):.1f}")
    if ttfts:
        print(f"до першого фрагмента мс: p50={percentile(ttfts, 0.5):.1f}, p95={percentile(ttfts, 0.95):.1f}, max={max(ttfts):.1f}")
    if gens:
        print(f"генерація мс: p50={percentile(gens, 0.5):.1f}, p95={percentile(gens, 0.95):.1f}, max={max(gens):.1f}")

    print("\nза провайдером:")
    for prov, items in sorted(group(attempts, "provider").items(), key=lambda kv: str(kv[0])):
        vals = [float(x["duration_ms"]) for x in items]
        print(f"  {str(prov):<10} n={len(vals):<4} p50={percentile(vals, 0.5):.1f} мс  p95={percentile(vals, 0.95):.1f} мс  max={max(vals):.1f} мс")

    by_hour: dict[str, list[float]] = defaultdict(list)
    for r in attempts:
        by_hour[str(r.get("ts", ""))[:13]].append(float(r["duration_ms"]))
    print("\nза годиною (UTC):")
    for hr, vals in sorted(by_hour.items()):
        print(f"  {hr:<14} n={len(vals):<4} p50={percentile(vals, 0.5):.1f} мс  p95={percentile(vals, 0.95):.1f} мс")

    print("\nтоп-10 найповільніших викликів:")
    top = sorted(attempts, key=lambda r: float(r["duration_ms"]), reverse=True)[:10]
    for r in top:
        print(
            f"  {r.get('duration_ms', 0):>7.1f} мс  queue={r.get('queue_wait_ms', 0):>6.1f}  "
            f"ttft={str(r.get('first_token_ms') if r.get('first_token_ms') is not None else '—'):>6}  "
            f"draft={r.get('draft_id', '-')} req={r.get('request_id', '-')} "
            f"{r.get('provider')}/{r.get('model')} #{r.get('attempt')} {r.get('status')}"
        )


def failed(records: list[dict]) -> None:
    """Що й чому не вдалося?

    Невдалі спроби за видом збою; остаточні збої чернеток; частка
    чернеток із невдалою першою спробою, які все ж завершилися успіхом
    (чи окупилися повтори); вартість спроб, які нічого не дали.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    failed_attempts = [r for r in attempts if r.get("status") == "failed"]
    draft_failed = [r for r in records if r.get("event") == "draft.failed"]
    draft_done = [r for r in records if r.get("event") == "draft.done"]
    budget_hits = [r for r in records if r.get("event") == "llm.budget_exceeded"]

    print(f"невдалих спроб провайдера: {len(failed_attempts)} із {len(attempts)}")
    if failed_attempts:
        for kind, cnt in Counter(r.get("kind") or "unknown" for r in failed_attempts).most_common():
            print(f"  спроби {kind:<14} {cnt}")
    if budget_hits:
        print(f"  відмов через бюджет  {len(budget_hits)}")

    print(f"остаточних збоїв чернеток: {len(draft_failed)}")
    for kind, cnt in Counter(r.get("kind") or "unknown" for r in draft_failed).most_common():
        print(f"  чернетки {kind:<12} {cnt}")

    failed_first = {
        r.get("draft_id")
        for r in failed_attempts
        if r.get("attempt") == 1 and r.get("draft_id")
    }
    done_ids = {r.get("draft_id") for r in draft_done if r.get("draft_id")}
    rescued = failed_first & done_ids
    if failed_first:
        pct = len(rescued) / len(failed_first) * 100.0
        print(f"чернеток із невдалою 1-ю спробою: {len(failed_first)}; врятовано повторами: {len(rescued)} ({pct:.1f}%)")
    else:
        print("чернеток із невдалою 1-ю спробою: 0")

    wasted_cost = sum(float(r["cost"]) for r in failed_attempts if isinstance(r.get("cost"), (int, float)))
    print(f"вартість невдалих спроб: {wasted_cost:.6f} $")


def repeated(records: list[dict]) -> None:
    """Що ми робили двічі?

    Той самий ключ кешу кілька разів за короткий час (кандидати на кеш
    і питання «чому»); чернетки з кількома спробами (повтори шлюзу);
    клієнти з серіями замовлень за хвилину.
    """
    calls = [r for r in records if r.get("event") in ("llm.attempt", "llm.cache_hit") and r.get("cache_key")]
    by_key = group(calls, "cache_key")
    dup_keys = [(k, items) for k, items in by_key.items() if len(items) > 1]
    print(f"ключів кешу, що траплялися >1 разу: {len(dup_keys)}")
    for k, items in sorted(dup_keys, key=lambda kv: len(kv[1]), reverse=True)[:10]:
        hits = sum(1 for x in items if x.get("event") == "llm.cache_hit")
        samples = sorted({str(x.get("sample_id")) for x in items if x.get("sample_id")})
        print(f"  {k[:12]}…  всього={len(items)} (з кешу={hits}) зразки={','.join(samples)}")

    draft_end = [r for r in records if r.get("event") in ("draft.done", "draft.failed")]
    multi_try = [r for r in draft_end if (r.get("attempts") or 0) > 1]
    print(f"чернеток із кількома спробами (>1): {len(multi_try)} із {len(draft_end)}")
    for r in multi_try[:10]:
        print(f"  draft={r.get('draft_id')} attempts={r.get('attempts')} event={r.get('event')} provider={r.get('provider')}")

    created = [r for r in records if r.get("event") == "draft.created"]
    bursts: dict[tuple[str, str], int] = Counter()
    for r in created:
        bursts[(str(r.get("client")), str(r.get("ts", ""))[:16])] += 1
    hot = [(k, c) for k, c in bursts.items() if c >= 3]
    print(f"серій клієнтів (>=3 замовлення за хвилину): {len(hot)}")
    for (client, minute), cnt in sorted(hot, key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"  client={client} {minute} -> {cnt} замовлень")


def spend(records: list[dict]) -> None:
    """Скільки це коштувало?

    Вартість і токени за день, за модель, за клієнта; середня вартість
    чернетки; частка вартості, яка припала на спроби зі збоєм і на
    запасний варіант; скільки записів без вартості або з оцінкою.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    if not attempts:
        print("немає платних спроб llm.attempt")
        return

    total_cost = sum(float(r["cost"]) for r in attempts if isinstance(r.get("cost"), (int, float)))
    tok_in = sum(int(r.get("tokens_in") or 0) for r in attempts)
    tok_out = sum(int(r.get("tokens_out") or 0) for r in attempts)
    tok_cached = sum(int(r.get("tokens_cached") or 0) for r in attempts)
    estimated = sum(1 for r in attempts if r.get("cost_estimated"))
    no_cost = sum(1 for r in attempts if r.get("cost") is None)

    print(
        f"разом по llm.attempt ({len(attempts)}): {total_cost:.6f} $; "
        f"токени вхід={tok_in} (кешовано={tok_cached}), вихід={tok_out}; "
        f"оцінка={estimated}, без вартості={no_cost}"
    )

    by_day: dict[str, float] = defaultdict(float)
    by_model: dict[str, float] = defaultdict(float)
    by_client: dict[str, float] = defaultdict(float)
    for r in attempts:
        c = float(r["cost"]) if isinstance(r.get("cost"), (int, float)) else 0.0
        by_day[str(r.get("ts", ""))[:10]] += c
        by_model[str(r.get("model") or "unknown")] += c
        by_client[str(r.get("client") or "unknown")] += c

    print("за днем:")
    for day, c in sorted(by_day.items()):
        print(f"  {day}  {c:.6f} $")
    print("за моделлю:")
    for model, c in sorted(by_model.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {model:<22} {c:.6f} $")
    print("за клієнтом:")
    for client, c in sorted(by_client.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {client:<18} {c:.6f} $")

    failed_cost = sum(float(r["cost"]) for r in attempts if r.get("status") == "failed" and isinstance(r.get("cost"), (int, float)))
    fb_cost = sum(float(r["cost"]) for r in attempts if r.get("fallback") and isinstance(r.get("cost"), (int, float)))
    print(f"на спроби зі збоєм: {failed_cost:.6f} $; на запасний варіант: {fb_cost:.6f} $")

    done = [r for r in records if r.get("event") == "draft.done" and isinstance(r.get("cost"), (int, float))]
    if done:
        avg_all = sum(float(r["cost"]) for r in done) / len(done)
        print(f"середня вартість завершеної чернетки (з урахуванням вартості запису): {avg_all:.6f} $ (n={len(done)})")


def cache_report(records: list[dict]) -> None:
    """Що дав кеш?

    Влучання, промахи, обходи (`fresh`) і частка влучань; скільки
    звертань до провайдера й грошей заощаджено; які звернення
    повторювалися найчастіше.
    """
    hits = [r for r in records if r.get("event") == "llm.cache_hit"]
    bypasses = [r for r in records if r.get("event") == "llm.cache_bypass"]
    first_attempts = [
        r for r in records
        if r.get("event") == "llm.attempt" and r.get("attempt") == 1 and not r.get("fallback")
    ]
    misses = [r for r in first_attempts if not r.get("fresh")]

    total_eligible = len(hits) + len(misses)
    hit_rate = (len(hits) / total_eligible * 100.0) if total_eligible else 0.0
    saved_usd = sum(float(r["cost"]) for r in hits if isinstance(r.get("cost"), (int, float)))
    saved_in = sum(int(r.get("tokens_in") or 0) for r in hits)
    saved_out = sum(int(r.get("tokens_out") or 0) for r in hits)

    print(
        f"влучань={len(hits)}, промахів={len(misses)}, обходів(fresh)={len(bypasses)}; "
        f"частка влучань={hit_rate:.1f}%"
    )
    print(
        f"заощаджено: звертань={len(hits)}, токенів вхід={saved_in}, вихід={saved_out}, "
        f"грошей={saved_usd:.6f} $"
    )
    if hits:
        print("найчастіші влучання за зразками:")
        for sid, cnt in Counter(r.get("sample_id") for r in hits).most_common(8):
            print(f"  {sid}: {cnt}")


SECTIONS = {
    "summary": summary,
    "slow": slow,
    "failed": failed,
    "repeated": repeated,
    "spend": spend,
    "cache": cache_report,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", default="logs/app.jsonl")
    parser.add_argument("--since", help="брати записи від цієї дати/часу (ISO), наприклад 2026-10-23")
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"журналу немає: {path}", file=sys.stderr)
        return 1
    records = load(path, args.since)

    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        print(f"\n=== {name}")
        try:
            SECTIONS[name](records)
        except NotImplementedError as exc:
            print(f"(заготовка: {exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
