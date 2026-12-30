"""Check Qdrant connectivity without changing stored data."""

import sys

from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import Settings


def main() -> int:
    """Return zero when Qdrant responds, or one when the check fails."""
    try:
        settings = Settings()
    except ValidationError:
        print("Invalid configuration. Check repoLume Api/.env against .env.example.", file=sys.stderr)
        return 1

    client = QdrantClient(
        url=str(settings.qdrant_url),
        timeout=settings.qdrant_timeout_seconds,
    )
    try:
        result = client.get_collections()
    except (ResponseHandlingException, UnexpectedResponse):
        print(
            "Qdrant check failed. Check QDRANT_URL and run docker compose ps.",
            file=sys.stderr,
        )
        return 1
    finally:
        client.close()

    print("Qdrant connection successful.")
    print(f"Existing collections: {len(result.collections)}")
    print(f"Configured collection: {settings.qdrant_collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
