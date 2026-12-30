"""Inspect a temporary or cached clone without indexing or executing code."""

import argparse
import sys

from pydantic import ValidationError

from app.cloning import CloneError, clone_repository
from app.config import Settings
from app.repository_cache import cached_repository


def main() -> int:
    parser = argparse.ArgumentParser(description="Check public GitHub repository ingestion.")
    parser.add_argument("url", help="HTTPS GitHub repository root URL")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cache", action="store_true", help="Reuse the cached snapshot or fetch it once")
    mode.add_argument("--refresh", action="store_true", help="Fetch the latest default branch into the cache")
    parser.add_argument("--sources", action="store_true", help="Read and filter supported source files")
    parser.add_argument("--chunks", action="store_true", help="Read sources and display chunk locations")
    arguments = parser.parse_args()
    try:
        settings = Settings()
    except ValidationError:
        print("Invalid configuration. Check repoLume Api/.env against .env.example.", file=sys.stderr)
        return 1
    try:
        persistent = arguments.cache or arguments.refresh
        source = (
            cached_repository(arguments.url, settings, refresh=arguments.refresh)
            if persistent else clone_repository(arguments.url, settings)
        )
        with source as repository:
            print(f"Repository: {repository.url}")
            print(f"Commit SHA: {repository.commit_sha}")
            if persistent:
                print(f"Cached Git directory: {repository.git_dir}")
            else:
                print("Temporary bare clone downloaded successfully.")
            if arguments.sources or arguments.chunks:
                from app.source_files import read_source_files

                scan = read_source_files(repository, settings)
                print(f"Accepted source files: {len(scan.files)}")
                for source in scan.files:
                    print(f"  {source.path} ({source.language})")
                for reason, count in sorted(scan.skipped.items()):
                    print(f"Skipped {count}: {reason}")
                if arguments.chunks:
                    from app.chunking import chunk_source_files

                    chunks = chunk_source_files(scan.files, settings)
                    print(f"Total chunks: {len(chunks)}")
                    for chunk in chunks[:10]:
                        print(
                            f"  {chunk.path}:{chunk.start_line}-{chunk.end_line} "
                            f"({len(chunk.content)} characters)"
                        )
                    if len(chunks) > 10:
                        print("  Showing the first 10 chunks only.")
        if not persistent:
            print("Temporary clone cleaned up.")
    except (ValueError, CloneError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except OSError:
        print("Could not access Git storage. Check directory permissions and disk space.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
