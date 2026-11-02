import re
from collections import Counter, defaultdict

from evaluation.schemas import EvaluationDocument, RestorationCase
from schemas.documents import MARKER_PATTERN, AnonymizedDocument, MappingEntry, Metadata


def marker_regex(mapping):
    if not mapping:
        return None
    return re.compile("|".join(re.escape(key) for key in sorted(mapping, key=len, reverse=True)))


def actual_replacements(source: str, result: AnonymizedDocument) -> list[dict]:
    mapping = result.metadata.mapping
    if any(key in source or key not in result.text for key in mapping):
        raise ValueError("invalid_transform")
    new_markers = set(re.findall(MARKER_PATTERN, result.text)) - set(
        re.findall(MARKER_PATTERN, source)
    )
    if new_markers - mapping.keys():
        raise ValueError("invalid_transform")
    pattern = marker_regex(mapping)
    if pattern is None:
        if result.text != source:
            raise ValueError("invalid_transform")
        return []
    parts, replacements, cursor, position = [], [], 0, 0
    for match in pattern.finditer(result.text):
        prefix = result.text[cursor : match.start()]
        marker = match.group()
        entry = mapping[marker]
        parts.extend((prefix, entry.original))
        position += len(prefix)
        replacements.append(
            {"start": position, "end": position + len(entry.original), "marker": marker}
        )
        position += len(entry.original)
        cursor = match.end()
    parts.append(result.text[cursor:])
    if "".join(parts) != source:
        raise ValueError("invalid_transform")
    return replacements


def gold_case(document: EvaluationDocument) -> RestorationCase:
    """Mask outer spans once while retaining every nested gold mention for metrics."""
    spans = []
    for entity in sorted(document.entities, key=lambda item: (item.start, -item.end, item.type)):
        if spans and entity.start < spans[-1][1]:
            if entity.end <= spans[-1][1]:
                continue
            if entity.type != spans[-1][2]:
                raise ValueError(f"Conflicting overlapping entity types in {document.id}.")
            spans[-1] = (spans[-1][0], max(spans[-1][1], entity.end), entity.type)
        else:
            spans.append((entity.start, entity.end, entity.type))
    counts, values, mapping = Counter(), {}, {}
    parts, cursor = [], 0
    for start, end, kind in spans:
        original = document.text[start:end]
        key = (kind, original)
        if key not in values:
            while True:
                counts[kind] += 1
                marker = f"<{kind}_{counts[kind]}>"
                if marker not in document.text:
                    break
            values[key] = marker
            mapping[marker] = MappingEntry(original=original, type=kind)
        parts.extend((document.text[cursor:start], values[key]))
        cursor = end
    parts.append(document.text[cursor:])
    return RestorationCase(
        id=document.id,
        request=AnonymizedDocument(text="".join(parts), metadata=Metadata(mapping=mapping)),
    )


def validate_changed_case(case: RestorationCase, gold: RestorationCase, *, service=False):
    if case.request.metadata != gold.request.metadata:
        raise ValueError(f"Changed restoration metadata for {case.id}.")
    pattern = marker_regex(gold.request.metadata.mapping)
    if pattern is None:
        return
    expected = Counter(pattern.findall(gold.request.text))
    actual = Counter(pattern.findall(case.request.text))
    if service and actual != expected:
        raise ValueError(f"Transformation changed marker occurrences for {case.id}.")
    if not service and set(actual) != set(expected):
        raise ValueError(f"Prepared case lost a required marker for {case.id}.")


def restored_spans(case: RestorationCase, restored: str | None) -> list[dict]:
    pattern = marker_regex(case.request.metadata.mapping)
    if pattern is None:
        return []
    matches = list(pattern.finditer(case.request.text))
    counts = defaultdict(int)
    result = []
    # Only unique, unchanged literal separators establish coordinates. Avoid a
    # chain of wildcard regular expressions on potentially very long documents.
    separators, cursor = [], 0
    for match in matches:
        separators.append(case.request.text[cursor : match.start()])
        cursor = match.end()
    separators.append(case.request.text[cursor:])
    boundaries = None
    if restored is not None:
        if restored.startswith(separators[0]) and restored.endswith(separators[-1]):
            internal = separators[1:-1]
            if all(value and restored.count(value) == 1 for value in internal):
                boundaries = [len(separators[0])]
                for value in internal:
                    position = restored.find(value)
                    boundaries.extend((position, position + len(value)))
                boundaries.append(len(restored) - len(separators[-1]))
                if boundaries != sorted(boundaries):
                    boundaries = None
    for index, match in enumerate(matches):
        marker = match.group()
        row = {
            "marker": marker,
            "occurrence": counts[marker],
            "span": None,
            "languages": [],
            "context_languages": [],
            "location_status": "unresolved",
        }
        counts[marker] += 1
        if restored is None:
            row["location_status"] = "service_error"
        elif marker in restored:
            row["location_status"] = "placeholder_remaining"
        elif boundaries is not None:
            left, right = boundaries[2 * index : 2 * index + 2]
            if left < right:
                row["span"] = {"start": left, "end": right}
                row["location_status"] = "located"
        result.append(row)
    return result
