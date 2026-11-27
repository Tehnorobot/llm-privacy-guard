import re
from collections.abc import Iterable
from dataclasses import dataclass

DOT = r"(?: \. |\.)"
LABEL = r"[A-Za-z0-9]+(?:(?: - |-)[A-Za-z0-9]+)*"
LOCAL_PART = rf"[A-Za-z0-9_%+]+(?:(?:{DOT}| - |-)[A-Za-z0-9_%+]+)*"
EMAIL = re.compile(
    rf"(?<![A-Za-z0-9_%+.-]){LOCAL_PART}(?: @ |@){LABEL}(?:{DOT}{LABEL})*{DOT}[A-Za-z]{{2,}}"
)
IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
IPV4 = re.compile(rf"(?<!://)(?<![\d.])(?:{IPV4_OCTET}\.){{3}}{IPV4_OCTET}(?!\d)(?!\.\d)")
IPV6 = re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![0-9A-Fa-f:])")
VERSION_PREFIX = re.compile(r"(?:^|[\s(,;])(?:version|ver\.?|v)\s*$", re.IGNORECASE)
CARD = re.compile(r"(?<!\d)\d{4}(?:[ -]{1,3}\d{4}){3}(?!\d)")
PHONE_WITH_PREFIX = re.compile(
    r"(?<![\w+])(?:\+ ?7|8)[\s.-]*\(?[\s.-]*\d{3}[\s).\-]*\d{3}[\s.-]*\d{2}[\s.-]*\d{2}(?!\d)"
)
PHONE_PARENTHESIZED = re.compile(r"(?<!\d)\(\d{3}\)[\s.-]?\d{3}[\s.-]\d{2}[\s.-]\d{2}(?!\d)")
PHONE_INTERNATIONAL = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ ()-]{1,3}\d{2,4}){2,4}(?!\d)")
PHONE_SEPARATED = re.compile(r"(?<!\d)\d{3}-\d{3}-\d{2}-\d{2}(?!\d)")

PATTERNS = (
    ("CREDIT_CARD", CARD),
    ("EMAIL", EMAIL),
    ("IP_ADDRESS", IPV4),
    ("IP_ADDRESS", IPV6),
    ("PHONE", PHONE_WITH_PREFIX),
    ("PHONE", PHONE_PARENTHESIZED),
    ("PHONE", PHONE_INTERNATIONAL),
    ("PHONE", PHONE_SEPARATED),
)

TYPE_PRIORITY = {
    "CREDIT_CARD": 5,
    "EMAIL": 4,
    "IP_ADDRESS": 3,
    "PHONE": 2,
    "PERSON": 1,
}


@dataclass(frozen=True)
class DetectedSpan:
    start: int
    end: int
    type: str
    source: str
    marker: str | None = None


def _is_valid_card(value: str) -> bool:
    groups = re.findall(r"\d{4}", value)
    if len(groups) != 4:
        return False
    nums = [int(g) for g in groups]
    if all(1900 <= n <= 2099 for n in nums) and nums == sorted(nums):
        return False
    first = groups[0]
    return first[0] in {"3", "4", "5", "6"} or (2200 <= nums[0] <= 2720)


def _is_valid_international_phone(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 10 <= len(digits) <= 15


def _is_version_context(text: str, start: int) -> bool:
    prefix = text[max(0, start - 16) : start]
    return VERSION_PREFIX.search(prefix) is not None


def _strip_edge_chars(text: str, start: int, end: int, chars: str = " -.") -> tuple[int, int]:
    while start < end and text[start] in chars:
        start += 1
    while end > start and text[end - 1] in chars:
        end -= 1
    return start, end


def find_rule_spans(text: str) -> list[DetectedSpan]:
    """Return non-overlapping spans found by strict regex rules in source coordinates."""
    candidates: list[DetectedSpan] = []
    for value_type, pattern in PATTERNS:
        for match in pattern.finditer(text):
            start, end = _strip_edge_chars(text, match.start(), match.end())
            if start >= end:
                continue
            value = text[start:end]
            if value_type == "CREDIT_CARD" and not _is_valid_card(value):
                continue
            if pattern is IPV4 and _is_version_context(text, start):
                continue
            if pattern is PHONE_INTERNATIONAL and not _is_valid_international_phone(value):
                continue
            candidates.append(DetectedSpan(start=start, end=end, type=value_type, source="rule"))
    return resolve_spans(candidates)


def _overlaps(left: DetectedSpan, right: DetectedSpan) -> bool:
    return left.start < right.end and right.start < left.end


def _merge_same_type_overlaps(
    tier: list[DetectedSpan], fixed: list[DetectedSpan]
) -> list[DetectedSpan]:
    merged: list[DetectedSpan] = []
    ordered = sorted(tier, key=lambda s: (s.start, -s.end, -TYPE_PRIORITY.get(s.type, 0)))
    for span in ordered:
        was_merged = False
        for idx, existing in enumerate(merged):
            if existing.type == span.type and _overlaps(existing, span):
                combined = DetectedSpan(
                    start=min(existing.start, span.start),
                    end=max(existing.end, span.end),
                    type=existing.type,
                    source=existing.source,
                )
                if not any(_overlaps(combined, locked) for locked in fixed):
                    merged[idx] = combined
                    was_merged = True
                    break
        if not was_merged:
            merged.append(span)
    return merged


def resolve_spans(candidates: Iterable[DetectedSpan]) -> list[DetectedSpan]:
    """Reconcile duplicate and overlapping spans across LLM, rules, and NER.

    Priority order: llm > rule > ner. Within a non-LLM tier, overlapping spans of
    the same type are merged when safe, then non-overlapping spans are selected
    by length, start position, and type priority.
    """
    valid = [span for span in candidates if 0 <= span.start < span.end]
    if not valid:
        return []

    accepted: list[DetectedSpan] = []
    for source in ("llm", "rule", "ner"):
        tier = [span for span in valid if span.source == source]
        if not tier:
            continue
        if source == "llm":
            for span in sorted(tier, key=lambda s: (s.start, s.end)):
                if not any(_overlaps(span, existing) for existing in accepted):
                    accepted.append(span)
            continue

        remaining = [
            span for span in tier if not any(_overlaps(span, existing) for existing in accepted)
        ]
        if not remaining:
            continue

        merged = _merge_same_type_overlaps(remaining, accepted)
        tier_accepted: list[DetectedSpan] = []
        ordered = sorted(
            merged,
            key=lambda s: (-(s.end - s.start), s.start, -TYPE_PRIORITY.get(s.type, 0)),
        )
        for span in ordered:
            if not any(_overlaps(span, existing) for existing in tier_accepted):
                tier_accepted.append(span)
        accepted.extend(tier_accepted)

    return sorted(accepted, key=lambda s: (s.start, s.end))
