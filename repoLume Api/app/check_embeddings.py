"""Verify real local embeddings using short sample texts."""

from math import fsum, sqrt
import sys

from pydantic import ValidationError

from app.config import Settings
from app.embeddings import EmbeddingError, EmbeddingService


def main() -> int:
    try:
        settings = Settings()
    except ValidationError:
        print("Invalid configuration. Check repoLume Api/.env against .env.example.", file=sys.stderr)
        return 1

    print("Loading the embedding model on CPU. The first run may download model files.", flush=True)
    try:
        service = EmbeddingService(settings)
        vectors = service.embed_texts([
            "The user signs in with email and password.",
            "Authentication validates a user's login credentials.",
            "A pizza is baked in a hot oven.",
        ])
    except EmbeddingError as error:
        print(str(error), file=sys.stderr)
        return 1

    print(f"Model: {service.model_name}")
    print(f"Vector dimension: {service.dimension}")
    print(f"Input token limit: {service.token_limit}")
    print(f"Vectors generated: {len(vectors)}")
    print(f"First vector length: {sqrt(fsum(value * value for value in vectors[0])):.4f}")
    related = fsum(left * right for left, right in zip(vectors[0], vectors[1], strict=True))
    unrelated = fsum(left * right for left, right in zip(vectors[0], vectors[2], strict=True))
    print(f"Login vs authentication similarity: {related:.4f}")
    print(f"Login vs pizza similarity: {unrelated:.4f}")
    print("Embedding check successful. Nothing was written to Qdrant.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
