from uuid import uuid4

from openai import APIConnectionError, APIError, APITimeoutError

from diagnostics import log_event, request_scope, safe_identifier
from evaluation.prompts import LLM_JUDGE_RESTORATION_PROMPT
from evaluation.schemas import JudgeResult
from models.llms.litellm_model import InvalidLLMResponse


def parse_score(response: str) -> int:
    score = response.strip()
    if score not in {"0", "1", "2", "3"}:
        raise ValueError("Judge must return exactly one integer from 0 to 3.")
    return int(score)


async def evaluate_restoration(model, document, case, restored_text: str) -> JudgeResult:
    payload = {
        "source_text": document.text,
        "anonymized_text": case.request.text,
        "restored_text": restored_text,
        "metadata": case.request.metadata.model_dump(),
    }
    response = None
    try:
        with request_scope(
            uuid4().hex,
            component="evaluation",
            document_id=safe_identifier(case.id),
            operation="judge",
        ):
            response = await model.generate(LLM_JUDGE_RESTORATION_PROMPT, payload)
        parse_score(response)
        error = None
    except APITimeoutError:
        error = "timeout"
    except APIConnectionError:
        error = "connection_error"
    except APIError:
        error = "upstream_error"
    except (InvalidLLMResponse, ValueError):
        error = "invalid_response"
    log_event("evaluation", "judge_result", document_id=safe_identifier(case.id), error=error)
    return JudgeResult(id=case.id, response=response, error=error)
