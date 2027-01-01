import logging
import time
from typing import get_args
from uuid import uuid4

import httpx
from pydantic import ValidationError

from diagnostics import error_details, log_event, safe_identifier
from evaluation.schemas import HTTPResult
from schemas.documents import B2_FALLBACK_HEADER, B2Fallback


class EvaluationClient:
    def __init__(self, timeout: float | None = None, *, transport=None):
        self.client = httpx.AsyncClient(
            timeout=timeout, transport=transport, follow_redirects=False
        )

    async def post(self, identifier: str, url: str, payload: dict) -> HTTPResult:
        request_id = uuid4().hex
        started = time.monotonic()
        fields = {
            "request_id": request_id,
            "document_id": safe_identifier(identifier),
            "path": httpx.URL(url).path,
        }
        try:
            response = await self.client.post(
                url, json=payload, headers={"X-Request-ID": request_id}
            )
        except httpx.TimeoutException as error:
            log_event(
                "evaluation",
                "http_request_failed",
                level=logging.ERROR,
                **fields,
                elapsed_seconds=round(time.monotonic() - started, 3),
                **error_details(error),
            )
            return HTTPResult(id=identifier, http_status=None, response_body=None, error="timeout")
        except httpx.RequestError as error:
            log_event(
                "evaluation",
                "http_request_failed",
                level=logging.ERROR,
                **fields,
                elapsed_seconds=round(time.monotonic() - started, 3),
                **error_details(error),
            )
            return HTTPResult(
                id=identifier, http_status=None, response_body=None, error="connection_error"
            )
        log_event(
            "evaluation",
            "http_request_completed",
            **fields,
            server_request_id=safe_identifier(response.headers.get("x-request-id")),
            http_status=response.status_code,
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        fallback = response.headers.get(B2_FALLBACK_HEADER)
        return HTTPResult(
            id=identifier,
            http_status=response.status_code,
            response_body=response.text,
            error=None,
            b2_error=fallback if fallback in get_args(B2Fallback) and response.is_success else None,
        )

    async def close(self):
        await self.client.aclose()


def parse_response(row: HTTPResult, schema):
    if row.error is not None:
        return None, row.error
    if row.http_status is None or not 200 <= row.http_status < 300:
        return None, "http_error"
    if row.response_body is None:
        return None, "invalid_response"
    try:
        return schema.model_validate_json(row.response_body), None
    except ValidationError:
        return None, "invalid_response"


def operation_url(base_url, path: str) -> str:
    return str(base_url).rstrip("/") + path
