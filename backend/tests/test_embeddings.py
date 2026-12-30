"""Test embedding safeguards without loading or downloading model weights."""

from types import SimpleNamespace

import pytest

from app import embeddings
from app.config import Settings
from app.embeddings import EmbeddingError, EmbeddingService


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens, truncation, verbose):
        assert add_special_tokens is True
        assert truncation is False
        assert verbose is False
        return list(range(len(text.split()) + 2))


class FakeModel:
    max_seq_length = 6
    tokenizer = FakeTokenizer()

    def __init__(self):
        self.calls = []
        self.rows = None

    def get_embedding_dimension(self):
        return 3

    def encode(self, texts, **options):
        self.calls.append((texts, options))
        rows = self.rows if self.rows is not None else [[1.0, 0.0, 0.0] for _ in texts]
        return SimpleNamespace(tolist=lambda: rows)


@pytest.fixture
def service(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(embeddings, "_load_model", lambda settings: model)
    return EmbeddingService(Settings(_env_file=None)), model


def test_reads_dimension_and_token_limit_from_model(service):
    embedder, _ = service
    assert embedder.dimension == 3
    assert embedder.token_limit == 6
    assert embedder.count_tokens("two words") == 4


def test_batches_inputs_and_requests_normalized_vectors(service):
    embedder, model = service
    texts = ["first input", "second input"]
    vectors = embedder.embed_texts(texts)
    assert vectors == [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    passed_texts, options = model.calls[0]
    assert passed_texts == texts
    assert options["batch_size"] == 8
    assert options["normalize_embeddings"] is True
    assert options["prompt"] == ""


def test_empty_list_needs_no_encoding(service):
    embedder, model = service
    assert embedder.embed_texts([]) == []
    assert not model.calls


def test_query_uses_the_same_model(service):
    embedder, model = service
    assert embedder.embed_query("How does login work?") == [1.0, 0.0, 0.0]
    assert len(model.calls) == 1


@pytest.mark.parametrize("text", ["", "  ", "\n"])
def test_rejects_blank_input(service, text):
    embedder, model = service
    with pytest.raises(EmbeddingError, match="nonempty"):
        embedder.embed_texts([text])
    assert not model.calls


def test_rejects_oversized_input_before_encoding(service):
    embedder, model = service
    with pytest.raises(EmbeddingError, match="model limit"):
        embedder.embed_texts(["one two three four five"])
    assert not model.calls


@pytest.mark.parametrize("rows", [
    [[1.0, 0.0]],
    [[float("nan"), 0.0, 0.0]],
    [[0.0, 0.0, 0.0]],
    [],
])
def test_rejects_invalid_model_output(service, rows):
    embedder, model = service
    model.rows = rows
    with pytest.raises(EmbeddingError):
        embedder.embed_texts(["hello"])


def test_model_loading_failure_is_sanitized(monkeypatch):
    def fail(settings):
        raise OSError("internal details")

    monkeypatch.setattr(embeddings, "_load_model", fail)
    with pytest.raises(EmbeddingError, match="Could not load") as error:
        EmbeddingService(Settings(_env_file=None))
    assert "internal details" not in str(error.value)
