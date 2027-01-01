"""Targeted regex detectors for Russian business requisites (INN, KPP, BIK, OGRN)."""

import re

from schemas.documents import TextSpan

REQUISITE_TYPES = frozenset({"TAX_IDENTIFIER", "BANK_ROUTING_NUMBER", "ORG_REGISTRATION_ID"})

_SEP = r"[\s:\-\u2013\u2014№#]*"

_INN_KPP_PATTERN = re.compile(
    rf"(?i)(?<![а-яёa-z0-9])инн\s*/\s*кпп{_SEP}(?P<inn>\d{{10}}(?:\d{{2}})?)\s*/\s*(?P<kpp>\d{{9}})(?!\d)"
)
_INN_PATTERN = re.compile(
    rf"(?i)(?<![а-яёa-z0-9])инн(?:\s*/\s*кпп)?{_SEP}(?P<val>\d{{10}}(?:\d{{2}})?)(?!\d)"
)
_KPP_PATTERN = re.compile(rf"(?i)(?<![а-яёa-z0-9])кпп{_SEP}(?P<val>\d{{9}})(?!\d)")
_BIK_PATTERN = re.compile(rf"(?i)(?<![а-яёa-z0-9])бик{_SEP}(?P<val>\d{{9}})(?!\d)")
_OGRN_PATTERN = re.compile(
    rf"(?i)(?<![а-яёa-z0-9])огрн(?:ип)?{_SEP}(?P<val>\d{{13}}(?:\d{{2}})?)(?!\d)"
)


def _overlaps(start: int, end: int, existing: list[TextSpan]) -> bool:
    return any(start < span.end and end > span.start for span in existing)


def find_requisite_spans(text: str) -> list[TextSpan]:
    """Return non-overlapping digit spans for labeled INN, KPP, BIK, and OGRN/OGRNIP."""
    found: list[TextSpan] = []

    for match in _INN_KPP_PATTERN.finditer(text):
        for group_name in ("inn", "kpp"):
            start, end = match.span(group_name)
            if not _overlaps(start, end, found):
                found.append(TextSpan(start=start, end=end, entity_type="TAX_IDENTIFIER"))

    single_rules = (
        (_INN_PATTERN, "TAX_IDENTIFIER"),
        (_KPP_PATTERN, "TAX_IDENTIFIER"),
        (_BIK_PATTERN, "BANK_ROUTING_NUMBER"),
        (_OGRN_PATTERN, "ORG_REGISTRATION_ID"),
    )
    for pattern, entity_type in single_rules:
        for match in pattern.finditer(text):
            start, end = match.span("val")
            if not _overlaps(start, end, found):
                found.append(TextSpan(start=start, end=end, entity_type=entity_type))

    found.sort(key=lambda span: (span.start, span.end))
    return found
