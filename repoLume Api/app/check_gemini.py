"""Diagnose Gemini access and structured output using small synthetic requests."""

import json
import re

from google.genai import errors, types
from pydantic import ValidationError

from app.config import Settings
from app.generation import (
    GenerationError,
    GroundedDraft,
    _create_client,
    api_error_message,
    grounded_generation_config,
    generate_with_retry,
    request_error_message,
)


def diagnostic_message(error: Exception, settings: Settings) -> str:
    """Only this synthetic check displays a bounded, key-redacted provider message."""
    if isinstance(error, errors.APIError):
        message = str(error.message or "No diagnostic message supplied.")
    else:
        parts, seen = [], set()
        cause = error
        while cause is not None and id(cause) not in seen and len(parts) < 3:
            seen.add(id(cause))
            parts.append(f"{type(cause).__module__}.{type(cause).__name__}: {cause}")
            cause = cause.__cause__ or cause.__context__
        message = " | ".join(parts)
    if settings.gemini_api_key is not None:
        key = settings.gemini_api_key.get_secret_value()
        if key:
            message = message.replace(key, "[REDACTED]")
    message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", message)
    message = re.sub(r"([a-z][a-z0-9+.-]*://)[^/\s@]+@", r"\1[REDACTED]@", message, flags=re.IGNORECASE)
    message = "".join(char if char.isprintable() else " " for char in message)
    return message[:600]


def main() -> int:
    try:
        settings = Settings()
    except ValidationError:
        print("Invalid configuration. Check repoLume Api/.env locally.")
        return 1

    print(f"Testing model: {settings.gemini_model}")
    print("Checking plain access, then structured output (at most two attempts per request).")
    print("Docker is not required. No repository code is sent.")
    client = None
    phase = "plain request"
    try:
        client = _create_client(settings)
        plain = generate_with_retry(
            client,
            model=settings.gemini_model,
            contents="Reply with OK.",
            config=types.GenerateContentConfig(max_output_tokens=256),
        )
        if not plain.text or not plain.candidates or plain.candidates[0].finish_reason != types.FinishReason.STOP:
            raise GenerationError("The plain request did not produce a complete response.")
        print("Plain request successful: key and model can generate a response.")
        phase = "structured request"
        response = generate_with_retry(
            client,
            model=settings.gemini_model,
            contents=json.dumps({
                "question": "What does add(a, b) return?",
                "sources": [{
                    "id": "S1", "path": "example.py",
                    "content": "def add(a, b):\n    return a + b\n",
                }],
            }),
            config=grounded_generation_config(256),
        )
        if not response.candidates or response.candidates[0].finish_reason != types.FinishReason.STOP:
            raise GenerationError("The model did not complete its response.")
        draft = GroundedDraft.model_validate_json(response.text or "")
        if draft.insufficient_evidence or not draft.claims:
            raise GenerationError("The model did not answer the simple source question.")
        if any(set(claim.source_ids) != {"S1"} for claim in draft.claims):
            raise GenerationError("The model returned an invalid source citation.")
        print("Model check successful: received a complete structured answer citing S1.")
        return 0
    except errors.APIError as error:
        print(f"Gemini rejected the {phase} (HTTP {error.code}).")
        print(api_error_message(error))
        print(f"Provider diagnostic (key redacted): {diagnostic_message(error, settings)}")
        if phase == "plain request":
            print("The structured schema was not sent; resolve this access/request error first.")
        else:
            print("Plain access worked; the structured-output request needs investigation.")
    except GenerationError as error:
        print(f"Model check failed: {error}")
    except ValidationError:
        print("Model check failed: the response did not match the required JSON schema.")
    except Exception as error:
        print(f"Failed during {phase}: {request_error_message(error, settings.gemini_timeout_seconds)}")
        print(f"Connection diagnostic (key redacted): {diagnostic_message(error, settings)}")
    finally:
        if client is not None:
            client.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
