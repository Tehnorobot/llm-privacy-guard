import re

DOT = r"(?: \. |\.)"
LABEL = r"[A-Za-z0-9]+(?:(?: - |-)[A-Za-z0-9]+)*"
EMAIL = re.compile(rf"[A-Za-z0-9._%+-]+(?: @ |@){LABEL}(?:{DOT}{LABEL})*{DOT}[A-Za-z]{{2,}}")
IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
IPV4 = re.compile(rf"(?<!://)(?<![\d.])(?:{IPV4_OCTET}\.){{3}}{IPV4_OCTET}(?!\d)(?!\.\d)")
IPV6 = re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![0-9A-Fa-f:])")
CARD = re.compile(r"(?<!\d)\d{4}(?:[ -]{1,3}\d{4}){3}(?!\d)")
PHONE_WITH_PREFIX = re.compile(
    r"(?<![\w+])(?:\+ ?7|8)[\s-]*\(?[\s-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)"
)
PHONE_INTERNATIONAL = re.compile(r"(?<![\w+])\+ ?\d{1,3}(?:[ ()-]{0,3}\d{2,4}){2,4}(?!\d)")
PHONE_SEPARATED = re.compile(r"(?<!\d)\d{3}[ -]\d{3}[ -]\d{2}[ -]\d{2}(?!\d)")

PATTERNS = (
    ("CREDIT_CARD", CARD),
    ("EMAIL", EMAIL),
    ("IP_ADDRESS", IPV4),
    ("IP_ADDRESS", IPV6),
    ("PHONE", PHONE_WITH_PREFIX),
    ("PHONE", PHONE_INTERNATIONAL),
    ("PHONE", PHONE_SEPARATED),
)


def find_values(text: str) -> dict[str, str]:
    """Return values that strict rules find in the text, mapped to their types."""
    found: dict[str, str] = {}
    for value_type, pattern in PATTERNS:
        for match in pattern.finditer(text):
            value = match.group().strip(" -")
            if value not in found:
                found[value] = value_type
    return found
