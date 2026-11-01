import argparse
import json
import re
import sys
import time
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import extraction, images
from app.images import ImageError
from app.llm import LLMError
from app.rules import Issue


SAMPLES = ROOT / "samples"
EXPECTED_PATH = SAMPLES / "expected.json"
CRITICAL_FIELDS = {"supplier.iban", "supplier.code", "total"}


def flatten(value: object, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            result.update(flatten(child, path))
        return result
    if isinstance(value, list):
        result = {}
        for index, child in enumerate(value):
            result.update(flatten(child, f"{prefix}.{index}"))
        return result
    return {prefix: value}


def normalize(path: str, value: object) -> object:
    if value is None:
        return None
    if path.endswith((".quantity", ".price", ".amount", ".total_without_vat", ".vat", ".total")):
        try:
            return Decimal(str(value)).quantize(Decimal("0.01"))
        except (InvalidOperation, ValueError):
            return value
    if isinstance(value, str):
        text = unicodedata.normalize("NFKC", value).casefold().strip()
        if path.endswith(".iban"):
            return re.sub(r"[^a-z0-9]", "", text).upper()
        if path.endswith(".code"):
            return re.sub(r"\D", "", text)
        text = text.replace("’", "'").replace("ʼ", "'").replace("`", "'")
        return " ".join(text.split())
    return value


def catches_field(issues: list[Issue], field: str) -> bool:
    return any(
        issue.field == field
        or issue.field.startswith(f"{field}.")
        or field.startswith(f"{issue.field}.")
        for issue in issues
    )


def sample_variant(path: Path, expectation: dict | None = None) -> str:
    if expectation and expectation.get("variant"):
        return expectation["variant"]
    if path.parent.name == "clean":
        return "clean"
    if path.parent.name == "own":
        return "own"
    suffixes = ("blur", "lowres", "jpeg", "faded", "photo", "crop")
    for suffix in suffixes:
        if path.stem.endswith(f"-{suffix}"):
            return suffix
    return "degraded"


def run_pass(
    expected: dict,
    image_max_side: int | None = None,
    request_delay: float = 7,
) -> dict:
    previous_max_side = images.IMAGE_MAX_SIDE
    if image_max_side is not None:
        images.IMAGE_MAX_SIDE = image_max_side

    records = {}
    request_count = 0
    try:
        for folder in ("clean", "degraded", "own"):
            directory = SAMPLES / folder
            if not directory.exists():
                continue
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                    continue
                relative = path.relative_to(SAMPLES).as_posix()
                if relative not in expected:
                    raise ValueError(f"Додайте правильні значення для {relative} до samples/expected.json.")

                expectation = expected[relative]
                document_result = None
                try:
                    if request_count:
                        time.sleep(request_delay)
                    request_count += 1
                    for attempt in range(3):
                        try:
                            result = extraction.process(path.read_bytes())
                            break
                        except LLMError as exc:
                            if exc.status_code != 429 or attempt == 2:
                                raise
                            print("Rate limit; waiting 60 seconds before retrying.", flush=True)
                            time.sleep(60)
                    document_result = result.document or {}
                    issues = result.issues
                    fields_expected = flatten(expectation["fields"])
                    fields_actual = flatten(document_result)
                    comparisons = {}
                    for field, expected_value in fields_expected.items():
                        actual_value = fields_actual.get(field)
                        if expected_value is None and actual_value is None:
                            label = "correct"
                        elif actual_value is None:
                            label = "omission"
                        elif expected_value is None:
                            label = "hallucination"
                        elif normalize(field, expected_value) == normalize(field, actual_value):
                            label = "correct"
                        else:
                            label = "error"
                        discrepancy = label in {"error", "hallucination"}
                        comparisons[field] = {
                            "expected": expected_value,
                            "actual": actual_value,
                            "label": label,
                            "caught": catches_field(issues, field) if discrepancy else None,
                            "critical": field in CRITICAL_FIELDS,
                        }
                    records[relative] = {
                        "variant": sample_variant(path, expectation),
                        "expected_checks": expectation["expected_checks"],
                        "actual_checks": sorted({issue.rule for issue in issues}),
                        "missing_expected_checks": sorted(
                            set(expectation["expected_checks"]) - {issue.rule for issue in issues}
                        ),
                        "additional_checks": sorted(
                            {issue.rule for issue in issues} - set(expectation["expected_checks"])
                        ),
                        "decision_expected": expectation["expected_decision"],
                        "decision_actual": result.decision,
                        "decision_matches": result.decision == expectation["expected_decision"],
                        "comparisons": comparisons,
                        "document": document_result,
                        "issues": [issue.__dict__ for issue in issues],
                        "image": result.image,
                        "model": result.model,
                        "elapsed": result.elapsed,
                        "usage": result.usage,
                        "raw_response": result.raw_response,
                    }
                except (ImageError, LLMError) as exc:
                    records[relative] = {
                        "variant": sample_variant(path, expectation),
                        "error": str(exc),
                        "error_status": getattr(exc, "status_code", None),
                    }
    finally:
        images.IMAGE_MAX_SIDE = previous_max_side
    return {
        "image_max_side": image_max_side or previous_max_side,
        "request_delay_seconds": request_delay,
        "samples": records,
    }


def summarize(run: dict) -> dict:
    groups = {}
    decision_matrix = {}
    for record in run["samples"].values():
        if "error" in record:
            group = groups.setdefault(record["variant"], {"files": 0, "errors": 0})
            group["files"] += 1
            group["errors"] += 1
            continue
        group = groups.setdefault(
            record["variant"],
            {
                "files": 0,
                "correct": 0,
                "errors": 0,
                "omissions": 0,
                "hallucinations": 0,
                "caught": 0,
                "silent_errors": 0,
                "decisions_matched": 0,
                "prompt_tokens": 0,
                "critical_correct": 0,
                "critical_total": 0,
            },
        )
        group["files"] += 1
        group["decisions_matched"] += int(record["decision_matches"])
        group["prompt_tokens"] += (record.get("usage") or {}).get("prompt_tokens", 0)
        expected_decision = record["decision_expected"]
        actual_decision = record["decision_actual"]
        decision_row = decision_matrix.setdefault(expected_decision, {})
        decision_row[actual_decision] = decision_row.get(actual_decision, 0) + 1
        for comparison in record["comparisons"].values():
            label = comparison["label"]
            if label == "correct":
                group["correct"] += 1
            elif label == "error":
                group["errors"] += 1
            elif label == "omission":
                group["omissions"] += 1
            elif label == "hallucination":
                group["hallucinations"] += 1
            if label in {"error", "hallucination"}:
                group["caught"] += int(bool(comparison["caught"]))
                group["silent_errors"] += int(
                    not comparison["caught"] and actual_decision == "auto"
                )
            if comparison["critical"]:
                group["critical_total"] += 1
                group["critical_correct"] += int(label == "correct")
    return {"by_variant": groups, "decision_matrix": decision_matrix}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--compare-image-max-side", type=int)
    parser.add_argument("--request-delay-seconds", type=float, default=7)
    args = parser.parse_args()

    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    if args.compare_image_max_side is not None and args.compare_image_max_side < 1:
        parser.error("--compare-image-max-side має бути додатним числом")
    if args.request_delay_seconds < 0:
        parser.error("--request-delay-seconds має бути невідʼємним числом")
    baseline = run_pass(expected, request_delay=args.request_delay_seconds)
    output = {"baseline": baseline, "baseline_summary": summarize(baseline)}
    if args.compare_image_max_side is not None:
        changed = run_pass(
            expected,
            args.compare_image_max_side,
            request_delay=args.request_delay_seconds,
        )
        output["comparison"] = changed
        output["comparison_summary"] = summarize(changed)

    destination = args.output if args.output.is_absolute() else ROOT / args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено результати {len(baseline['samples'])} зразків: {destination}")
    print(json.dumps(output["baseline_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
