from collections import Counter, defaultdict

from evaluation.metrics import aggregate_anonymization, aggregate_restoration, ratio
from evaluation.storage import write_json


def build_report(
    run_id,
    documents,
    anonymization,
    restoration,
    prepared_configured,
    entity_groups,
    annotation_errors,
):
    groups = defaultdict(list)
    for document in documents:
        groups[(document.dataset, None)].append(document.id)
        groups[(document.dataset, tuple(document.languages))].append(document.id)
    results = []
    for (dataset, languages), identifiers in groups.items():
        ids = set(identifiers)
        anonymization_rows = [anonymization[i] for i in identifiers]
        fallbacks = Counter(row["b2_error"] for row in anonymization_rows if row.get("b2_error"))
        result = {
            "dataset": dataset,
            "anonymization": aggregate_anonymization(anonymization_rows),
            "restoration": {
                mode: aggregate_restoration(
                    [row for key, row in restoration[mode].items() if key in ids],
                    configured=mode == "service" or prepared_configured,
                )
                for mode in restoration
            },
        }
        if fallbacks:
            result["b2_fallbacks_by_reason"] = dict(fallbacks)
        if languages is not None:
            result["languages"] = list(languages)
        results.append(result)
    entity_results = []
    for key, counts in sorted(entity_groups.items()):
        dataset, kind, languages, context_languages = key
        entity_results.append(
            {
                "dataset": dataset,
                "type": kind,
                "languages": list(languages),
                "context_languages": list(context_languages),
                **counts,
                "recall_char": ratio(counts["masked_chars"], counts["gold_chars"]),
                "complete_mention_recall": ratio(
                    counts["complete_mentions"], counts["total_mentions"]
                ),
            }
        )
    status = "completed"
    if annotation_errors or any(
        mode["status"] in {"incomplete", "review_required"}
        or mode["controls"]["judge_errors"]
        or mode["controls"]["judge_conflicts"]
        for row in results
        for mode in row["restoration"].values()
    ):
        status = "incomplete"
    return {
        "run_id": run_id,
        "status": status,
        "results": results,
        "entity_groups": entity_results,
        "language_annotation_errors": annotation_errors,
    }


def write_report(root, report):
    write_json(root / "report.json", report)

    def display(value):
        if value is None:
            return "N/A"
        return f"{value:.4f}"

    modes = list(report["results"][0]["restoration"]) if report["results"] else []
    judge_headers = "".join(f" {mode.title()} judge (0–3) |" for mode in modes)
    lines = [
        f"# Evaluation: {report['run_id']}",
        "",
        f"Status: {report['status']}",
        "",
        "| Dataset | Languages | Precision | Recall | F1 | Complete mentions | "
        f"Anonymization errors |{judge_headers}",
        "|---|---|---:|---:|---:|---:|---:|" + "---:|" * len(modes),
    ]
    for row in report["results"]:
        anonymization = row["anonymization"]
        languages = ", ".join(row["languages"]) if "languages" in row else "all"
        values = [
            display(anonymization[key])
            for key in (
                "precision_char",
                "recall_char",
                "f1_char",
                "complete_mention_recall",
                "processing_error_rate",
            )
        ]
        values.extend(display(row["restoration"][mode]["restoration_judge_mean"]) for mode in modes)
        lines.append(f"| {row['dataset']} | {languages} | " + " | ".join(values) + " |")
    if modes:
        lines.extend(
            [
                "",
                "Restoration modes are reported separately. Controls are excluded from the "
                "main judge mean. See report.json for counts, errors, mode status, and entity "
                "language groups.",
                "",
                "## Restoration Details",
                "",
                "| Dataset | Languages | Mode | Main / control cases | Judge mean | "
                "Processing errors | Judge errors | Status |",
                "|---|---|---|---:|---:|---:|---:|---|",
            ]
        )
    for row in report["results"]:
        languages = ", ".join(row["languages"]) if "languages" in row else "all"
        for mode, values in row["restoration"].items():
            cases = f"{values['main_cases']} / {values['controls']['attempted']}"
            mean = display(values["restoration_judge_mean"])
            judge_errors = values["judge_errors"] + values["controls"]["judge_errors"]
            lines.append(
                f"| {row['dataset']} | {languages} | {mode} | {cases} | {mean} | "
                f"{values['processing_errors']} | {judge_errors} | {values['status']} |"
            )
    fallbacks = [
        (row["dataset"], reason, count)
        for row in report["results"]
        if "languages" not in row
        for reason, count in sorted(row.get("b2_fallbacks_by_reason", {}).items())
    ]
    if fallbacks:
        lines.extend(
            ["", "## NER Fallbacks", "", "| Dataset | B2 error | Documents |", "|---|---|---:|"]
        )
        lines.extend(f"| {dataset} | {reason} | {count} |" for dataset, reason, count in fallbacks)
    lines.extend(
        [
            "",
            "## Source Coverage",
            "",
            f"Excluded invalid documents: {len(report['excluded_documents'])}.",
            f"Ignored annotation regions: {report['ignored_regions']}; "
            f"ignored non-whitespace positions: {report['ignored_chars']}.",
            "",
        ]
    )
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
