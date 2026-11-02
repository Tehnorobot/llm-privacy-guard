import asyncio

from evaluation.alignment import validate_changed_case
from evaluation.client import parse_response
from evaluation.schemas import HTTPResult, RestorationCase
from evaluation.storage import append_jsonl, journal, write_jsonl
from schemas.documents import AnonymizedDocument, TextDocument
from transformation_service.service import placeholders


def parse_transformation(row, seed):
    response, error = parse_response(row, TextDocument)
    if error is not None:
        return None, error
    case = RestorationCase(
        id=seed.id,
        request=AnonymizedDocument(text=response.text, metadata=seed.request.metadata),
    )
    try:
        validate_changed_case(case, seed, service=True)
        if placeholders(response.text) != placeholders(seed.request.text):
            raise ValueError("Changed unknown placeholders.")
    except ValueError:
        return None, "invalid_transform"
    return case, None


async def transform_cases(client, url: str, seeds: list[RestorationCase], root):
    path = root / "transformation.responses.jsonl"
    saved = journal(path, latest_attempt=True)
    if saved.keys() - {case.id for case in seeds}:
        raise ValueError("Unexpected transformation response IDs.")
    cases, errors = [], []
    for index, seed in enumerate(seeds, 1):
        case, error = None, "not_requested"
        if seed.id in saved:
            case, error = parse_transformation(HTTPResult.model_validate(saved[seed.id]), seed)
        for attempt in range(3):
            if error is None:
                break
            if attempt:
                await asyncio.sleep(2 ** (attempt - 1))
            row = await client.post(seed.id, url, {"text": seed.request.text})
            append_jsonl(path, row.model_dump())
            saved[seed.id] = row.model_dump()
            case, error = parse_transformation(row, seed)
            if error is not None:
                print(f"Transformation {seed.id}: {error}; attempt {attempt + 1}/3", flush=True)
        if error is None:
            cases.append(case)
        else:
            errors.append({"id": seed.id, "reason": error})
        if index % 100 == 0:
            print(f"Transformation: {index}/{len(seeds)}", flush=True)
    write_jsonl(root / "restoration.service.jsonl", (case.model_dump() for case in cases))
    return cases, errors
