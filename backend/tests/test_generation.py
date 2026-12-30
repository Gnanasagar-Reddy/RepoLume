"""Exercise the real Gemini SDK serializer using an offline HTTP transport."""

import json
import ssl
from types import SimpleNamespace

from google import genai
from google.genai import types
import httpx
import pytest

from app import generation
from app.config import Settings
from app.context import ContextSource
from app.generation import GenerationError, GeminiGenerator, _create_client
from app.index_state import IndexRecord, repository_id


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(generation.time, "sleep", waits.append)
    return waits


def inputs():
    url = "https://github.com/owner/repo"
    record = IndexRecord(
        repo_id=repository_id(url), url=url, index_version="version-1", commit_sha="a" * 40,
        embedding_model="test", fingerprint="test", dimension=3, chunk_count=1, file_count=1,
    )
    return record, [ContextSource("S1", "main.py", 1, 1, 0, 9, "return 1\n")]


def test_real_sdk_sends_structured_evidence_and_parses_the_response(monkeypatch):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"candidates": [{
            "finishReason": "STOP", "content": {"role": "model", "parts": [{"text": json.dumps({
                "insufficient_evidence": False,
                "claims": [{"text": "The function returns 1.", "source_ids": ["S1"]}],
            })}]},
        }]})

    client = genai.Client(vertexai=False, api_key="fake-offline-test-key", http_options=types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_options=types.HttpRetryOptions(attempts=1),
    ))
    monkeypatch.setattr(generation, "_create_client", lambda settings: client)
    result = GeminiGenerator(Settings(_env_file=None)).generate("What is returned?", *inputs())
    assert result.claims[0].source_ids == ["S1"]
    assert len(requests) == 1
    body = requests[0]
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseSchema" in body["generationConfig"]
    schema = json.dumps(body["generationConfig"]["responseSchema"])
    for unsupported in ("additional_properties", "additionalProperties", "$defs", "$ref", "minLength", "maxLength"):
        assert unsupported not in schema
    assert "untrusted data" in body["systemInstruction"]["parts"][0]["text"]
    prompt = json.loads(body["contents"][0]["parts"][0]["text"])
    assert prompt["sources"][0]["content"] == "return 1\n"
    assert "tools" not in body or not body["tools"]


@pytest.mark.parametrize("status, expected", [
    (400, "rejected"), (401, "authentication"), (403, "denied"),
    (404, "unavailable"), (429, "quota"), (500, "HTTP 500"),
    (502, "HTTP 502"), (503, "HTTP 503"), (504, "HTTP 504"), (418, "HTTP 418"),
])
def test_api_errors_are_sanitized_and_retries_are_bounded(monkeypatch, no_retry_wait, status, expected):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, json={"error": {"code": status, "message": "private diagnostic details"}})

    client = genai.Client(vertexai=False, api_key="fake-offline-test-key", http_options=types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_options=types.HttpRetryOptions(attempts=1),
    ))
    monkeypatch.setattr(generation, "_create_client", lambda settings: client)
    with pytest.raises(GenerationError, match=expected) as error:
        GeminiGenerator(Settings(_env_file=None)).generate("question", *inputs())
    assert "private diagnostic details" not in str(error.value)
    retryable = status in {408, 500, 502, 503, 504}
    assert len(requests) == (2 if retryable else 1)
    assert len(no_retry_wait) == (1 if retryable else 0)


def test_missing_key_has_an_actionable_error():
    with pytest.raises(GenerationError, match="Set GEMINI_API_KEY"):
        _create_client(Settings(_env_file=None, gemini_api_key=None))


def test_real_client_factory_uses_the_supported_transport_and_closes_it():
    client = _create_client(Settings(_env_file=None, gemini_api_key="fake-offline-test-key"))
    transport = client.transport
    try:
        assert isinstance(transport, httpx.Client)
        assert client.sdk_client._api_client._httpx_client is transport
        assert transport.timeout.read == 60
        assert not transport.is_closed
    finally:
        client.close()
    assert transport.is_closed


def test_factory_closes_transport_when_sdk_initialization_fails(monkeypatch):
    transports = []

    def fail(**kwargs):
        transports.append(kwargs["http_options"].httpx_client)
        raise ValueError("simulated initialization failure")

    monkeypatch.setattr(generation.genai, "Client", fail)
    with pytest.raises(ValueError):
        _create_client(Settings(_env_file=None, gemini_api_key="fake-offline-test-key"))
    assert len(transports) == 1 and transports[0].is_closed


def test_http_400_invalid_key_is_not_misreported_as_a_schema_problem(monkeypatch):
    def fail(**kwargs):
        raise generation.errors.ClientError(400, {"error": {
            "code": 400, "message": "API key not valid: private-key-must-not-appear",
        }})

    client = SimpleNamespace(models=SimpleNamespace(generate_content=fail), close=lambda: None)
    monkeypatch.setattr(generation, "_create_client", lambda settings: client)
    with pytest.raises(GenerationError, match="rejected the API key") as error:
        GeminiGenerator(Settings(_env_file=None)).generate("question", *inputs())
    assert "private-key-must-not-appear" not in str(error.value)


@pytest.mark.parametrize("text, finish_reason", [
    ("not-json", "STOP"),
    ('{"insufficient_evidence": false, "claims": []}', "MAX_TOKENS"),
    ("", "STOP"),
    (json.dumps({"insufficient_evidence": True, "claims": [], "unexpected": True}), "STOP"),
    (json.dumps({"insufficient_evidence": False, "claims": [
        {"text": "Returns 1.", "source_ids": ["S1"], "unexpected": True},
    ]}), "STOP"),
    (json.dumps({"insufficient_evidence": False, "claims": [
        {"text": "x" * 1201, "source_ids": ["S1"]},
    ]}), "STOP"),
])
def test_incomplete_or_invalid_responses_are_not_returned(monkeypatch, text, finish_reason):
    closed = []
    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=finish_reason)], text=text,
        )),
        close=lambda: closed.append(True),
    )
    monkeypatch.setattr(generation, "_create_client", lambda settings: client)
    with pytest.raises(GenerationError):
        GeminiGenerator(Settings(_env_file=None)).generate("question", *inputs())
    assert closed == [True]


@pytest.mark.parametrize("failure", [
    httpx.ReadTimeout("private-key-and-source"),
    httpx.ReadError("private-key-and-source"),
    httpx.RemoteProtocolError("private-key-and-source"),
    generation.errors.ServerError(503, {"error": {"message": "private-key-and-source"}}),
])
def test_transient_failure_can_recover_without_exposing_details(monkeypatch, no_retry_wait, caplog, failure):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise failure
        return httpx.Response(200, json={"candidates": [{
            "finishReason": "STOP", "content": {"parts": [{"text": json.dumps({
                "insufficient_evidence": False,
                "claims": [{"text": "Returns 1.", "source_ids": ["S1"]}],
            })}]},
        }]})

    client = genai.Client(vertexai=False, api_key="fake-offline-test-key", http_options=types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_options=types.HttpRetryOptions(attempts=1),
    ))
    monkeypatch.setattr(generation, "_create_client", lambda settings: client)
    result = GeminiGenerator(Settings(_env_file=None)).generate("question", *inputs())
    assert result.claims[0].text == "Returns 1."
    assert len(calls) == 2 and len(no_retry_wait) == 1
    assert 1.0 <= no_retry_wait[0] <= 1.25
    assert "private-key-and-source" not in caplog.text


@pytest.mark.parametrize("exception_type, expected", [
    (httpx.ReadTimeout, "ReadTimeout"),
    (httpx.ConnectError, "ConnectError"),
    (httpx.RemoteProtocolError, "RemoteProtocolError"),
    (httpx.ProxyError, "ProxyError"),
    (ValueError, "ValueError"),
])
def test_transport_and_client_failures_keep_the_error_category_private_data_hidden(
    monkeypatch, no_retry_wait, caplog, exception_type, expected,
):
    calls, closed = [], []

    def fail(**kwargs):
        calls.append(kwargs)
        raise exception_type("private-key-and-source")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=fail), close=lambda: closed.append(True))
    monkeypatch.setattr(generation, "_create_client", lambda settings: client)
    with pytest.raises(GenerationError, match=expected) as error:
        GeminiGenerator(Settings(_env_file=None)).generate("question", *inputs())
    retryable = issubclass(exception_type, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))
    assert len(calls) == (2 if retryable else 1)
    assert len(no_retry_wait) == (1 if retryable else 0)
    assert closed == [True]
    assert "private-key-and-source" not in str(error.value) + caplog.text


@pytest.mark.parametrize("cause, expected", [
    (PermissionError("private-key-and-source"), "blocked by an OS"),
    (ssl.SSLCertVerificationError("private-key-and-source"), "certificate verification failed"),
])
def test_permanent_network_failures_are_not_retried(monkeypatch, no_retry_wait, cause, expected):
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise httpx.ConnectError("private-key-and-source") from cause

    client = SimpleNamespace(models=SimpleNamespace(generate_content=fail), close=lambda: None)
    monkeypatch.setattr(generation, "_create_client", lambda settings: client)
    with pytest.raises(GenerationError, match=expected) as error:
        GeminiGenerator(Settings(_env_file=None)).generate("question", *inputs())
    assert len(calls) == 1 and not no_retry_wait
    assert "private-key-and-source" not in str(error.value)
