"""Resolve typed spans from the RuBERT ensemble and the B2 detector."""

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from ipaddress import AddressValueError, IPv4Address

from schemas.documents import MARKER_PATTERN, TextSpan

TAG_ALIASES = {
    "ACCOUNTNUM": "BANK_ACCOUNT",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "DATEOFBIRTH": "DATE_OF_BIRTH",
    "TAXNUM": "TAX_IDENTIFIER",
    "TELEPHONENUM": "PHONE",
}
FIELD_FAMILIES = {
    "BUILDINGNUM": "ADDRESS",
    "CITY": "ADDRESS",
    "DRIVERLICENSENUM": "PERSONAL_ID",
    "GIVENNAME": "PERSON",
    "IDCARDNUM": "PERSONAL_ID",
    "PASSWORD": "TOKEN",
    "SOCIALNUM": "PERSONAL_ID",
    "STREET": "ADDRESS",
    "SURNAME": "PERSON",
    "ZIPCODE": "ADDRESS",
}
FIELD_LABELS = {
    "ADDRESS": r"\b(?:адрес|город|улица|дом|почтовый|индекс|address|street|zip|city)\b"
    r"|\b(?:г|ул|д)\.",
    "BANK_ACCOUNT": r"\b(?:сч[её]т\w*|iban|bank account)\b|\b[рк]/с\b",
    "BANK_ROUTING_NUMBER": r"\b(?:бик|bic|routing number)\b",
    "CREDIT_CARD": r"\b(?:номер карты|банковская карта|credit card|card number)\b",
    "DATE_OF_BIRTH": r"\b(?:рождени\w*|date of birth|birthday|dob)\b",
    "ORDER_ID": r"\b(?:заказ\w*|order)\b",
    "ORG_REGISTRATION_ID": r"\b(?:огрн(?:ип)?|ogrn)\b",
    "PERSON": r"\b(?:фио|имя|фамили\w*|отчеств\w*|получатель|клиент|сотрудник|name)\b",
    "PERSONAL_ID": r"\b(?:паспорт\w*|снилс|полис\w*|водительск\w*|удостоверени\w*|passport|ssn)\b",
    "PHONE": r"\b(?:телефон|тел|моб|phone|mobile|факс|fax)\b",
    "SHIPMENT_ID": r"\b(?:трек\w*|отправлени\w*|shipment|tracking)\b",
    "TAX_IDENTIFIER": r"\b(?:инн|кпп|tax id)\b",
    "TOKEN": r"\b(?:пароль|токен|password|token|secret|api key)\b",
    "USERNAME": r"\b(?:логин|login|username)\b",
}
FIELD_LABELS = {kind: re.compile(pattern, re.IGNORECASE) for kind, pattern in FIELD_LABELS.items()}
FIELD_LABEL_WINDOW = 42
EMAIL_FORMAT = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
IP_PORT_FORMAT = re.compile(r"(?P<address>[0-9.]+):(?P<port>[0-9]{1,5})")
PRIMARY_NER_SOURCES = {"redmadrobot", "hard_data"}
ADDITIONAL_66K_TYPES = {"CITY", "USERNAME"}


def _evidence(text: str, span: TextSpan, requisites: set[TextSpan]) -> tuple[bool, bool]:
    """Return whether a format or a nearby field label supports the type."""
    if span in requisites:
        return True, False
    value = text[span.start : span.end]
    if span.entity_type == "EMAIL" and EMAIL_FORMAT.fullmatch(value):
        return True, False
    if span.entity_type == "IP_ADDRESS":
        match = IP_PORT_FORMAT.fullmatch(value)
        if match and int(match["port"]) <= 65535:
            try:
                IPv4Address(match["address"])
            except AddressValueError:
                return False, False
            return True, False
    family = FIELD_FAMILIES.get(span.entity_type, span.entity_type)
    label = FIELD_LABELS.get(family)
    left = text[max(0, span.start - FIELD_LABEL_WINDOW) : span.start]
    return False, label is not None and label.search(left) is not None


def _length(text: str, span: TextSpan) -> int:
    return sum(not char.isspace() for char in text[span.start : span.end])


def _maximum_coverage(rated: list[tuple[TextSpan, tuple[int, int]]]) -> list[TextSpan]:
    """Select disjoint spans by confirmed coverage, then total coverage."""
    ordered = sorted(rated, key=lambda item: (item[0].end, item[0].start, item[0].entity_type))
    ends = [span.end for span, _ in ordered]
    best = [(0, 0)]
    predecessors = []
    chosen = []
    for index, (span, (confirmed, total)) in enumerate(ordered):
        previous = bisect_right(ends, span.start, 0, index)
        previous_confirmed, previous_total = best[previous]
        take = (previous_confirmed + confirmed, previous_total + total)
        predecessors.append(previous)
        chosen.append(take > best[-1])
        best.append(max(take, best[-1]))

    selected = []
    index = len(ordered)
    while index:
        if chosen[index - 1]:
            selected.append(ordered[index - 1][0])
            index = predecessors[index - 1]
        else:
            index -= 1
    return selected[::-1]


def select_ner_spans(
    text: str, predictions: dict[str, list[TextSpan]], requisites: set[TextSpan]
) -> list[TextSpan]:
    """Build one NER mask in two passes over the predictions of all three models."""
    reserved = [match.span() for match in re.finditer(MARKER_PATTERN, text)]
    sources_by_span = defaultdict(set)
    for source, spans in predictions.items():
        for span in spans:
            if not 0 <= span.start < span.end <= len(text):
                raise ValueError("RuBERT produced a span outside the document.")
            value = text[span.start : span.end]
            start = span.end - len(value.lstrip())
            end = span.start + len(value.rstrip())
            if start < end and not any(start < right and left < end for left, right in reserved):
                tag = TAG_ALIASES.get(span.entity_type, span.entity_type)
                sources_by_span[TextSpan(start, end, tag)].add(source)

    primary = []
    additional = []
    for span, sources in sources_by_span.items():
        rated = (span, (0, _length(text, span)))
        if PRIMARY_NER_SOURCES & sources or any(_evidence(text, span, requisites)):
            primary.append(rated)
        elif span.entity_type in ADDITIONAL_66K_TYPES:
            additional.append(rated)

    selected = _maximum_coverage(primary)
    ends = [span.end for span in selected]
    disjoint = []
    for span, score in additional:
        index = bisect_right(ends, span.start)
        if index == len(selected) or span.end <= selected[index].start:
            disjoint.append((span, score))
    return sorted(selected + _maximum_coverage(disjoint), key=lambda span: span.start)


def merge_spans(
    text: str, ner: list[TextSpan], b2: list[TextSpan], requisites: set[TextSpan]
) -> list[TextSpan]:
    """Combine two disjoint masks without a fixed preference for either branch."""
    tags_by_range = defaultdict(Counter)
    for span in ner + b2:
        tag = TAG_ALIASES.get(span.entity_type, span.entity_type)
        tags_by_range[span.start, span.end][tag] += 1

    rated = []
    for (start, end), counts in tags_by_range.items():
        ranked = []
        for tag, support in counts.items():
            span = TextSpan(start, end, tag)
            format_match, field_label = _evidence(text, span, requisites)
            ranked.append(((not format_match, not field_label, -support, tag), span))
        (no_format, _, _, _), span = min(ranked, key=lambda item: item[0])
        length = _length(text, span)
        confirmed = length if not no_format or counts.total() == 2 else 0
        rated.append((span, (confirmed, length)))

    return _maximum_coverage(rated)
