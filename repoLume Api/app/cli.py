"""RepoLume API's first persistent indexing and semantic-search commands."""

import argparse
from contextlib import redirect_stdout
import sys
from time import perf_counter

from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.answering import answer_question
from app.cloning import CloneError
from app.config import Settings
from app.embeddings import EmbeddingError, EmbeddingService
from app.generation import GenerationError
from app.indexing import RepositoryIndex
from app.repositories import validate_github_url
from app.vector_store import VectorStore


def main() -> int:
    parser = argparse.ArgumentParser(description="RepoLume API repository indexing and semantic search")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Index a public repository or reuse its completed index")
    index.add_argument("url")
    index.add_argument("--reindex", action="store_true", help="Build a new version from GitHub")
    update = commands.add_parser("update", help="Fetch latest code and reuse matching embeddings")
    update.add_argument("url")
    repair = commands.add_parser("repair", help="Restore the local record from a verified Qdrant backup")
    repair.add_argument("url")
    prune = commands.add_parser("prune", help="Preview inactive versions for one repository")
    prune.add_argument("url")
    prune.add_argument("--apply", action="store_true", help="Delete inactive versions for this repository")
    search = commands.add_parser("search", help="Retrieve source evidence from an existing index")
    search.add_argument("url")
    search.add_argument("question")
    ask = commands.add_parser("ask", help="Generate an evidence-based answer with source citations")
    ask.add_argument("url")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="Print the structured response as JSON")
    arguments = parser.parse_args()
    store = None
    try:
        url = validate_github_url(arguments.url)
        settings = Settings()
        print("Loading the embedding model on CPU...", file=sys.stderr, flush=True)
        with redirect_stdout(sys.stderr):
            embedder = EmbeddingService(settings)
        store = VectorStore(settings, embedder.dimension)
        application = RepositoryIndex(settings, embedder, store)
        started = perf_counter()
        if arguments.command in {"index", "update", "repair"}:
            if arguments.command == "index":
                print("Checking the active index; new imports may take a few minutes...", flush=True)
                record, reused = application.index(url, force=arguments.reindex)
                print("Reused the completed index; no re-embedding." if reused else "Index completed and activated.")
            elif arguments.command == "repair":
                record = application.repair(url)
                print("Verified vectors and restored the local record from Qdrant.")
            else:
                result = application.update(url)
                record = result.record
                if result.same_version:
                    print("Commit unchanged. Existing index retained.")
                elif result.changes is None:
                    print("Upgraded a legacy index. No previous file manifest was available.")
                else:
                    changes = result.changes
                    print(f"Added {len(changes.added)}, modified {len(changes.modified)}, "
                          f"deleted {len(changes.deleted)}, renamed {len(changes.renamed)}, "
                          f"unchanged {len(changes.unchanged)}")
                print(f"Embeddings generated: {result.generated}; reused: {record.chunk_count - result.generated}")
            print(f"Commit: {record.commit_sha}")
            print(f"Index version: {record.index_version}")
            print(f"Files: {record.file_count}; chunks: {record.chunk_count}")
        elif arguments.command == "prune":
            versions = application.prune(url, apply=arguments.apply)
            for version, count in sorted(versions.items()):
                print(f"{version}: {count} inactive chunks")
            print(f"{len(versions)} inactive versions, {sum(versions.values())} chunks.")
            print("Cleanup complete." if arguments.apply else "Preview only. Use --apply to delete these versions.")
        elif arguments.command == "search":
            record, hits = application.search(url, arguments.question)
            print(f"Retrieved {len(hits)} source candidates at commit {record.commit_sha}:")
            for number, hit in enumerate(hits, start=1):
                print(f"[{number}] {hit.path}:{hit.start_line}-{hit.end_line} (similarity {hit.score:.4f})")
                print(f"    {hit.url}")
            print("These are retrieved candidates, not a generated answer.")
        else:
            print("Selected source snippets and your question may be sent to Gemini.", file=sys.stderr, flush=True)
            result = answer_question(application, url, arguments.question)
            if arguments.json:
                print(result.model_dump_json(indent=2))
            else:
                print(result.answer)
                for citation in result.citations:
                    print(f"[{citation.id}] {citation.path}:{citation.start_line}-{citation.end_line}")
                    print(f"    {citation.url}")
                print(f"Index version: {result.index_version}")
                print(f"Insufficient evidence: {result.insufficient_evidence}")
        print(f"{arguments.command} time after model loading: {perf_counter() - started:.2f}s", file=sys.stderr)
    except ValidationError:
        print("Invalid configuration or stored index record. Check .env and local index state.", file=sys.stderr)
        return 1
    except (EmbeddingError, CloneError, GenerationError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except (ResponseHandlingException, UnexpectedResponse):
        print("Qdrant request failed. Start Docker Desktop and the Qdrant container; check QDRANT_URL.", file=sys.stderr)
        return 1
    except OSError:
        print("Could not read or write local index state. Check directory access.", file=sys.stderr)
        return 1
    finally:
        if store is not None:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
