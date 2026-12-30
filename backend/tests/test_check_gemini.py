"""Diagnose access separately from structured output without live API calls."""

import json

from google import genai
from google.genai import types
import httpx

from app import check_gemini, generation
from app.config import Settings


def setup_check(monkeypatch, handler):
    key = "fake-private-test-key"
    settings = Settings(_env_file=None, gemini_api_key=key)
    client = genai.Client(vertexai=False, api_key=key, http_options=types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_options=types.HttpRetryOptions(attempts=1),
    ))
    monkeypatch.setattr(check_gemini, "Settings", lambda: settings)
    monkeypatch.setattr(check_gemini, "_create_client", lambda settings: client)
    return key


def completed(text):
    return httpx.Response(200, json={"candidates": [{
        "finishReason": "STOP",
        "content": {"role": "model", "parts": [{"text": text}]},
    }]})


def test_invalid_key_stops_before_schema_and_redacts_diagnostic(monkeypatch, capsys):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {
            "code": 400, "message": "API key not valid: fake-private-test-key",
        }})

    key = setup_check(monkeypatch, handler)
    assert check_gemini.main() == 1
    output = capsys.readouterr().out
    assert "rejected the API key" in output
    assert key not in output
    assert "[REDACTED]" in output
    assert len(requests) == 1
    assert "responseSchema" not in requests[0]["generationConfig"]
    assert "schema was not sent" in output


def test_schema_rejection_is_identified_after_plain_access_succeeds(monkeypatch, capsys):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return completed("OK")
        return httpx.Response(400, json={"error": {
            "code": 400, "message": "Unsupported field in responseSchema.",
        }})

    setup_check(monkeypatch, handler)
    assert check_gemini.main() == 1
    output = capsys.readouterr().out
    assert len(requests) == 2
    assert "responseSchema" in requests[1]["generationConfig"]
    assert "Unsupported field in responseSchema" in output
    assert "Plain access worked" in output


def test_success_requires_both_access_and_valid_cited_structured_output(monkeypatch, capsys):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return completed("OK")
        schema = json.dumps(body["generationConfig"]["responseSchema"])
        assert "additional_properties" not in schema
        assert "additionalProperties" not in schema
        return completed(json.dumps({
            "insufficient_evidence": False,
            "claims": [{"text": "It returns a + b.", "source_ids": ["S1"]}],
        }))

    setup_check(monkeypatch, handler)
    assert check_gemini.main() == 0
    assert len(requests) == 2
    assert "Model check successful" in capsys.readouterr().out


def test_network_diagnostic_identifies_the_phase_and_error_type(monkeypatch, capsys, caplog):
    calls = []
    monkeypatch.setattr(generation.time, "sleep", lambda delay: None)

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("fake-private-test-key synthetic-check-message")

    setup_check(monkeypatch, handler)
    assert check_gemini.main() == 1
    output = capsys.readouterr().out
    assert "Failed during plain request" in output and "ReadTimeout" in output
    assert len(calls) == 2
    assert "fake-private-test-key" not in output + caplog.text
    assert "Connection diagnostic (key redacted)" in output
    assert "synthetic-check-message" in output


def test_connection_diagnostic_redacts_keys_and_proxy_credentials():
    settings = Settings(_env_file=None, gemini_api_key="fake-private-test-key")
    cause = OSError("TLS connection failed at https://private-user:private-password@proxy.example")
    error = httpx.ConnectError("fake-private-test-key")
    error.__cause__ = cause
    message = check_gemini.diagnostic_message(error, settings)
    assert "ConnectError" in message and "OSError" in message
    assert "fake-private-test-key" not in message
    assert "private-user" not in message and "private-password" not in message
    assert "[REDACTED]" in message
    assert len(message) <= 600
