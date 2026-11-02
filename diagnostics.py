"""Structured diagnostics without document bodies, keys, or provider messages."""

import json
import logging
import re
import sys
import time
import traceback
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import uuid4

from openai import APIStatusError
from pydantic import ValidationError

LOG_DIRECTORY = Path(__file__).resolve().parent / "logs"
request_context = ContextVar("request_context", default=None)
LOGGER = logging.getLogger("privacy_guard")


class JSONFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps(
            {
                "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "level": record.levelname,
                "component": record.name.rsplit(".", 1)[-1],
                **record.details,
            },
            ensure_ascii=False,
        )


def configure_logging(component: str, directory: Path = LOG_DIRECTORY):
    logger = LOGGER.getChild(component)
    if logger.handlers:
        return
    directory.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = JSONFormatter()
    for handler in (
        RotatingFileHandler(
            directory / f"{component}.jsonl", maxBytes=10_000_000, backupCount=3, encoding="utf-8"
        ),
        logging.StreamHandler(sys.stderr),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def log_event(component: str, event: str, *, level=logging.INFO, **fields):
    context = request_context.get()
    if context is None:
        context = {}
    LOGGER.getChild(component).log(
        level, event, extra={"details": {"event": event, **context, **fields}}
    )


def safe_identifier(value):
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", value):
        return value
    return None


def error_details(exception: Exception) -> dict:
    """Keep stack locations and exception classes; exception text may contain PII."""
    chain, seen = [], set()
    current = exception
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        item = {
            "type": type(current).__name__,
            "frames": [
                {"file": frame.filename, "line": frame.lineno, "function": frame.name}
                for frame in traceback.extract_tb(current.__traceback__)
            ],
        }
        if isinstance(current, APIStatusError):
            item["upstream_status"] = current.status_code
            item["upstream_request_id"] = safe_identifier(current.request_id)
            if isinstance(current.body, dict):
                details = current.body.get("error", current.body)
                if isinstance(details, dict):
                    code = details.get("code")
                    known_codes = {
                        "context_length_exceeded",
                        "rate_limit_exceeded",
                        "insufficient_quota",
                        "invalid_api_key",
                        "model_not_found",
                        "server_error",
                        "timeout",
                        "content_filter",
                    }
                    if isinstance(code, str) and code in known_codes:
                        item["upstream_error_code"] = code
            # Do not include upstream bodies/messages: they can echo the input or credentials.
        if isinstance(current, ValidationError):
            item["validation_error_types"] = [
                entry["type"]
                for entry in current.errors(
                    include_input=False, include_context=False, include_url=False
                )
            ]
        chain.append(item)
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return {"exception_chain": chain}


@contextmanager
def request_scope(request_id: str, **fields):
    token = request_context.set({"request_id": request_id, **fields})
    try:
        yield
    finally:
        request_context.reset(token)


@asynccontextmanager
async def model_request(model: str):
    started = time.monotonic()
    context = request_context.get()
    component = "evaluation" if context is None else context.get("component", "evaluation")
    details = {"model": model}
    log_event(component, "llm_request_started", **details)
    try:
        yield details
    except Exception as error:
        log_event(
            component,
            "llm_request_failed",
            level=logging.ERROR,
            elapsed_seconds=round(time.monotonic() - started, 3),
            **details,
            **error_details(error),
        )
        raise
    else:
        log_event(
            component,
            "llm_request_completed",
            elapsed_seconds=round(time.monotonic() - started, 3),
            **details,
        )


def install_request_logging(app, component: str):
    @app.middleware("http")
    async def diagnostic_request(request, call_next):
        identifier = safe_identifier(request.headers.get("x-request-id"))
        if identifier is None:
            identifier = uuid4().hex
        started = time.monotonic()
        with request_scope(identifier, component=component):
            try:
                response = await call_next(request)
            except Exception as error:
                log_event(
                    component,
                    "http_request_failed",
                    level=logging.ERROR,
                    elapsed_seconds=round(time.monotonic() - started, 3),
                    **error_details(error),
                )
                raise
            route = request.scope.get("route")
            path = "<unmatched>" if route is None else route.path
            log_event(
                component,
                "http_request_completed",
                method=request.method,
                path=path,
                http_status=response.status_code,
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
            response.headers["X-Request-ID"] = identifier
            return response
