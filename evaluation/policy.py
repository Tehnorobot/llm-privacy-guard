"""Fixed protection policy; uncertain source labels are explicitly ignored."""

import re

from evaluation.datasets.base import InvalidSourceAnnotation
from evaluation.schemas import Entity, Span

CATEGORIES = {
    "PERSON": {
        "PERSON",
        "NAME",
        "FULL_NAME",
        "FIRST_NAME",
        "LAST_NAME",
        "MIDDLE_NAME",
        "SURNAME",
        "GIVEN_NAME",
        "FAMILY_NAME",
        "PATIENT_NAME",
    },
    "PHONE": {"PHONE", "PHONE_NUMBER", "TELEPHONE_NUMBER", "MOBILE_PHONE_NUMBER", "FAX_NUMBER"},
    "EMAIL": {"EMAIL", "EMAIL_ADDRESS"},
    "ADDRESS": {"ADDRESS", "STREET_ADDRESS", "POSTAL_ADDRESS", "HOME_ADDRESS", "STREET", "HOUSE"},
    "DATE_OF_BIRTH": {"DATE_OF_BIRTH", "DOB", "BIRTH_DATE"},
    "PERSONAL_ID": {
        "PERSONAL_ID",
        "PASSPORT",
        "PASSPORT_NUMBER",
        "DRIVER_LICENSE",
        "DRIVERS_LICENSE",
        "DRIVER_LICENSE_NUMBER",
        "DRIVERS_LICENSE_NUMBER",
        "SNILS",
        "OMS",
        "MILITARY_ID",
        "BIRTH_CERTIFICATE",
        "SSN",
        "SOCIAL_SECURITY_NUMBER",
        "NATIONAL_ID",
        "NATIONAL_ID_NUMBER",
        "MEDICAL_RECORD_NUMBER",
        "HEALTH_INSURANCE_NUMBER",
        "TAX_ID_NUMBER",
        "INSURANCE_ID",
        "PATIENT_ID",
        "NATIONAL_IDENTIFIER",
        "PERSONAL_TAX_ID",
    },
    "BANK_ACCOUNT": {"BANK_ACCOUNT", "BANK_ACCOUNT_NUMBER", "IBAN", "IBAN_CODE"},
    "CREDIT_CARD": {"CREDIT_CARD", "CREDIT_CARD_NUMBER"},
    "IP_ADDRESS": {"IP_ADDRESS", "IPV4", "IPV6", "IPV4_ADDRESS", "IPV6_ADDRESS"},
    "TOKEN": {
        "TOKEN",
        "API_KEY",
        "PASSWORD",
        "ACCESS_TOKEN",
        "SECRET",
        "SECRET_KEY",
        "AUTHENTICATION_TOKEN",
        "CREDENTIAL",
    },
}
NON_TARGET = {
    "ORGANIZATION",
    "ORGANISATION",
    "COMPANY",
    "COMPANY_NAME",
    "ORGANIZATION_NAME",
    "DATE",
    "TIME",
    "MONEY",
    "AMOUNT",
    "PROFESSION",
    "OCCUPATION",
    "JOB_TITLE",
    "EMPLOYMENT_STATUS",
    "BLOOD_TYPE",
    "RACE_ETHNICITY",
    "GENDER",
    "SEX",
    "AGE",
    "URL",
    "WEBSITE",
    "WEBSITE_URL",
    "MARITAL_STATUS",
    "RELIGION",
    "NATIONALITY",
    "LANGUAGE",
    "EDUCATION_LEVEL",
    "CURRENCY",
    "PERCENTAGE",
    "HEIGHT",
    "WEIGHT",
}
AMBIGUOUS = {
    "COUNTRY",
    "CITY",
    "STATE",
    "REGION",
    "DISTRICT",
    "LOCATION",
    "POSTAL_CODE",
    "ZIP_CODE",
    "INN",
    "TAX_ID",
    "CODE",
    "ID",
    "IDENTIFIER",
    "VEHICLE_IDENTIFIER",
    "USERNAME",
    "USER_NAME",
    "USER_ID",
    "ACCOUNT_NUMBER",
    "LICENSE_PLATE",
    "DEVICE_ID",
    "DEVICE_IDENTIFIER",
    "MAC_ADDRESS",
    "COORDINATES",
    "GPS_COORDINATES",
    "LATITUDE",
    "LONGITUDE",
    "BIOMETRIC_IDENTIFIER",
    "HEALTH_CONDITION",
    "MEDICATION",
    "DIAGNOSIS",
    "MEDICAL_CONDITION",
    "FINANCIAL_STATUS",
}
LABELS = {label: target for target, labels in CATEGORIES.items() for label in labels}
LABELS.update(
    {
        "ADDRESS_PERSONAL": "ADDRESS",
        "ADDRESS_WORK": "ADDRESS",
        "FIRST_GIVEN_NAME": "PERSON",
        "LAST_FAMILY_NAME": "PERSON",
        "PREFERRED_NAME": "PERSON",
        "CREDIT_CARD_NUMBERS": "CREDIT_CARD",
        "CREDIT_DEBIT_CARD": "CREDIT_CARD",
        "DRIVING_LICENSE_NUMBER": "PERSONAL_ID",
        "NATIONAL_IDENTIFICATION_NUMBER": "PERSONAL_ID",
        "EMPLOYEE_ID_NUMBER": "PERSONAL_ID",
        "EMPLOYEE_ID": "PERSONAL_ID",
        "CUSTOMER_ID": "PERSONAL_ID",
        "CUSTOMER_REFERENCE_NUMBER": "PERSONAL_ID",
        "BUILDING_BADGE_CARD_NUMBER": "PERSONAL_ID",
        "HEALTH_PLAN_BENEFICIARY_NUMBER": "PERSONAL_ID",
        "PERSONAL_EMAIL_ADDRESS": "EMAIL",
        "WORK_EMAIL_ADDRESS": "EMAIL",
        "TELEPHONE_NUMBERS_PERSONAL": "PHONE",
        "TELEPHONE_NUMBERS_WORK": "PHONE",
        "STATIC_IP_ADDRESS": "IP_ADDRESS",
        "CVV": "TOKEN",
        "PIN": "TOKEN",
        "HTTP_COOKIE": "TOKEN",
    }
)
NON_TARGET.update(
    {
        "ORG_NAME",
        "BUSINESS_TITLE",
        "DATE_TIME",
        "CITIZENSHIP_STATUS",
        "COMPENSATION_AND_SALARY",
        "CRIME",
        "DISCIPLINARY_ACTION",
        "PERFORMANCE_ASSESSMENT",
        "PROFESSIONAL_BACKGROUND",
        "PEP_STATUS",
        "POLITICAL_PARTY",
        "POLITICAL_VIEW",
        "TRADE_UNION_MEMBERSHIP",
        "SEX_ORIENTATION",
        "SEXUALITY",
        "RELIGIOUS_BELIEF",
        "ALLERGY_INFORMATION",
        "MEDICAL_INFORMATION",
        "SICKNESS_DAY_RECORDS",
        "ACCOUNT_STATEMENTS",
        "SWIFT_BIC",
        "BANK_ROUTING_NUMBER",
    }
)
AMBIGUOUS.update(
    {
        "COUNTRY_OF_RESIDENCE",
        "PLACE_OF_BIRTH",
        "GEOLOCATION_DATA",
        "COORDINATE",
        "COUNTY",
        "POSTCODE",
        "TAX_REFERENCE_NUMBER",
        "SOCIAL_MEDIA_IDENTIFIERS",
        "EMERGENCY_CONTACT_DETAILS",
        "UNIQUE_ID",
        "CERTIFICATE_LICENSE_NUMBER",
    }
)


def normalize_label(label: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", label.upper()).strip("_")


def annotation(text, start, end, label, original, decisions, identifier, *, uncertain=False):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise InvalidSourceAnnotation("invalid_offsets")
    if original is not None and text[start:end] != original:
        raise InvalidSourceAnnotation("annotation_text_mismatch")
    label = normalize_label(label)
    if label not in LABELS and label not in NON_TARGET and label not in AMBIGUOUS:
        raise ValueError(f"Unreviewed label {label} in {identifier}; update the shared policy.")
    if uncertain or label in AMBIGUOUS:
        decisions.append(
            {
                "id": identifier,
                "start": start,
                "end": end,
                "label": label,
                "decision": "ignore",
                "reason": "uncertain_disclosure" if uncertain else "context_required",
            }
        )
        return None, Span(start=start, end=end)
    if label in NON_TARGET:
        return None, None
    return Entity(start=start, end=end, type=LABELS[label]), None


def resolve_annotation_overlaps(entities, decisions):
    """Explicit target spans supply context for otherwise ambiguous annotations."""
    ordered = sorted(entities, key=lambda entity: (entity.start, entity.end))
    for index, entity in enumerate(ordered):
        for other in ordered[index + 1 :]:
            if other.start >= entity.end:
                break
            if entity.type == other.type:
                continue
            same_span = entity.start == other.start and entity.end == other.end
            nested = (entity.start <= other.start and other.end <= entity.end) or (
                other.start <= entity.start and entity.end <= other.end
            )
            if same_span or not nested:
                raise InvalidSourceAnnotation("conflicting_target_annotations")
    ignored, exclusions, corrections = [], [], []
    for decision in decisions:
        start, end = decision["start"], decision["end"]
        overlaps = [entity for entity in entities if entity.start < end and start < entity.end]
        if overlaps and decision["reason"] == "uncertain_disclosure":
            raise InvalidSourceAnnotation("conflicting_disclosure_annotations")
        fragments = [(start, end)]
        for entity in overlaps:
            remaining = []
            for left, right in fragments:
                if entity.end <= left or right <= entity.start:
                    remaining.append((left, right))
                    continue
                if left < entity.start:
                    remaining.append((left, entity.start))
                if entity.end < right:
                    remaining.append((entity.end, right))
            fragments = remaining
        if overlaps:
            corrections.append(
                {
                    **decision,
                    "decision": "resolve_overlap",
                    "reason": "explicit_target_takes_precedence",
                    "remaining_regions": [
                        {"start": left, "end": right} for left, right in fragments
                    ],
                }
            )
        for left, right in fragments:
            ignored.append(Span(start=left, end=right))
            exclusions.append({**decision, "start": left, "end": right})
    return ignored, exclusions, corrections
