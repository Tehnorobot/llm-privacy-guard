"""Pure metric calculations over saved source annotations and API results."""

from collections import Counter


def ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def positions(text: str, spans, ignored=()) -> set[int]:
    excluded = {i for span in ignored for i in range(span.start, span.end)}
    return {
        i
        for span in spans
        for i in range(span.start, span.end)
        if not text[i].isspace() and i not in excluded
    }


def anonymization_counts(document, replacements: list[dict], error: str | None) -> dict:
    from evaluation.schemas import Span

    gold = positions(document.text, document.entities, document.ignore_regions)
    masked = set()
    if error is None:
        masked = positions(
            document.text,
            [Span(start=r["start"], end=r["end"]) for r in replacements],
            document.ignore_regions,
        )
    mentions = [
        positions(document.text, [entity], document.ignore_regions) for entity in document.entities
    ]
    return {
        "attempted": 1,
        "tp_char": len(gold & masked),
        "fp_char": len(masked - gold),
        "fn_char": len(gold - masked),
        "complete_mentions": sum(bool(mention) and mention <= masked for mention in mentions),
        "total_mentions": len(mentions),
        "processing_errors": int(error is not None),
        "errors_by_reason": {} if error is None else {error: 1},
    }


def aggregate_anonymization(rows: list[dict]) -> dict:
    keys = (
        "attempted",
        "tp_char",
        "fp_char",
        "fn_char",
        "complete_mentions",
        "total_mentions",
        "processing_errors",
    )
    result = {key: sum(row[key] for row in rows) for key in keys}
    reasons = Counter()
    for row in rows:
        reasons.update(row["errors_by_reason"])
    tp, fp, fn = result["tp_char"], result["fp_char"], result["fn_char"]
    result.update(
        {
            "precision_char": ratio(tp, tp + fp),
            "recall_char": ratio(tp, tp + fn),
            "f1_char": ratio(2 * tp, 2 * tp + fp + fn),
            "complete_mention_recall": ratio(result["complete_mentions"], result["total_mentions"]),
            "processing_error_rate": ratio(result["processing_errors"], result["attempted"]),
            "errors_by_reason": dict(reasons),
        }
    )
    return result


def aggregate_restoration(rows: list[dict], *, configured: bool) -> dict:
    main = [row for row in rows if not row["control"]]
    controls = [row for row in rows if row["control"]]
    errors = sum(row["judge_error"] for row in main)
    conflicts = sum(bool(row["judge_conflict"]) for row in main)
    counts = Counter(str(row["score"]) for row in main if row["score"] is not None)
    reasons = Counter(
        row["processing_error"] for row in rows if row["processing_error"] is not None
    )
    status = "completed"
    if not configured:
        status = "not_configured"
    elif errors:
        status = "incomplete"
    elif conflicts:
        status = "review_required"
    mean = None
    if not errors and not conflicts:
        mean = ratio(sum(int(key) * count for key, count in counts.items()), len(main))
    return {
        "status": status,
        "attempted": len(rows),
        "main_cases": len(main),
        "judge_errors": errors,
        "judge_conflicts": conflicts,
        "judge_score_counts": {str(i): counts[str(i)] for i in range(4)},
        "restoration_judge_mean": mean,
        "processing_errors": sum(reasons.values()),
        "processing_error_rate": ratio(sum(reasons.values()), len(rows)),
        "errors_by_reason": dict(reasons),
        "controls": {
            "attempted": len(controls),
            "judge_errors": sum(row["judge_error"] for row in controls),
            "judge_conflicts": sum(bool(row["judge_conflict"]) for row in controls),
            "judge_score_counts": {
                str(i): sum(row["score"] == i for row in controls) for i in range(4)
            },
        },
    }
