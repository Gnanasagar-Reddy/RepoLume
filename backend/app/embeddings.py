"""Generate normalized local embeddings without silently truncating inputs."""

from math import fsum, isfinite, sqrt
from typing import TYPE_CHECKING

from app.config import Settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbeddingError(RuntimeError):
    """The model could not load or safely embed the supplied inputs."""


def _load_model(settings: Settings) -> "SentenceTransformer":
    # Import only when needed: URL checks and ordinary unit tests stay lightweight.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        settings.embedding_model,
        device="cpu",
        cache_folder=str(settings.embedding_cache_dir),
        local_files_only=settings.embedding_local_files_only,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )


class EmbeddingService:
    """Load one model instance and reuse it for documents and questions."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self.batch_size = settings.embedding_batch_size
        try:
            self._model = _load_model(settings)
            dimension = self._model.get_embedding_dimension()
            token_limit = self._model.max_seq_length
        except Exception:
            raise EmbeddingError(
                "Could not load the embedding model. Check internet access, "
                "the model name, and the model cache. For offline use, download "
                "the model first, then set EMBEDDING_LOCAL_FILES_ONLY=true."
            ) from None

        if not isinstance(dimension, int) or dimension < 1:
            raise EmbeddingError("The model did not provide a valid vector dimension.")
        if not isinstance(token_limit, int) or token_limit < 1:
            raise EmbeddingError("The model did not provide a valid input token limit.")
        self.dimension = dimension
        self.token_limit = token_limit
        try:
            self.model_revision = self._model[0].auto_model.config._commit_hash
        except (AttributeError, TypeError, KeyError, IndexError):
            self.model_revision = None

    def count_tokens(self, text: str) -> int:
        """Include model special tokens when checking whether an input fits."""
        try:
            return len(self._model.tokenizer.encode(
                text, add_special_tokens=True, truncation=False, verbose=False,
            ))
        except Exception:
            raise EmbeddingError("Could not tokenize an embedding input.") from None

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Keep input order and reject invalid inputs before generating vectors."""
        if not texts:
            return []
        for position, text in enumerate(texts, start=1):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(f"Input {position} must be nonempty text.")
            count = self.count_tokens(text)
            if count > self.token_limit:
                raise EmbeddingError(
                    f"Input {position} has {count} tokens; the model limit is "
                    f"{self.token_limit}. Split it into smaller chunks first."
                )

        try:
            result = self._model.encode(
                texts,
                batch_size=self.batch_size,
                prompt="",
                precision="float32",
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors = result.tolist()
        except Exception:
            raise EmbeddingError("The embedding model could not encode the inputs.") from None

        if len(vectors) != len(texts):
            raise EmbeddingError("The model returned the wrong number of vectors.")
        for vector in vectors:
            if len(vector) != self.dimension or not all(isfinite(value) for value in vector):
                raise EmbeddingError("The model returned an invalid embedding vector.")
            norm = sqrt(fsum(value * value for value in vector))
            if abs(norm - 1.0) > 0.001:
                raise EmbeddingError("The model returned a vector that is not normalized.")
        return vectors

    def embed_query(self, question: str) -> list[float]:
        """Use the same model and input checks for a retrieval question."""
        return self.embed_texts([question])[0]
