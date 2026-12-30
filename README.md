# RepoLume

RepoLume is an AI-powered codebase intelligence platform that transforms GitHub
repositories into interactive knowledge bases using RAG, semantic search, and
LLMs. Developers can explore code, understand implementations, and get
context-aware answers with precise source citations.

The Phase 1 CLI indexes a specific commit of a public GitHub repository,
retrieves relevant code, and asks Gemini to explain it. Each citation links to
the exact lines in that commit. FastAPI, PostgreSQL, authentication, and a
React interface are planned for later phases.

## How it works

```text
Public GitHub URL -> cached shallow Git snapshot -> file filtering
 -> language-aware chunks -> model-token-limit checks -> local CPU embeddings
 -> staged Qdrant index -> active record with file manifest -> Qdrant metadata backup

Question -> local embedding -> repository/version-filtered search
 -> bounded, deduplicated evidence -> Gemini structured claims
 -> citation validation -> explanation and commit-pinned links
```

The embedding baseline is `sentence-transformers/all-MiniLM-L6-v2`. Model dimension
and input length are read from the loaded model. Its first use downloads model
files. Gemini is a separate hosted generation service, configured through `.env`.

## Prerequisites

- Windows with Command Prompt (CMD), Git, uv, and Python 3.12.
- Docker Desktop with Linux containers for Qdrant-backed commands.
- Internet access for GitHub, the first embedding-model download, and Gemini.
- A Gemini API key for generated answers. Obtain it in
  [Google AI Studio](https://aistudio.google.com/apikey).

The commands below use CMD syntax. Start in the project root.

## First-time setup

```bat
uv python install 3.12
uv venv --python 3.12
call .venv\Scripts\activate.bat
cd backend
uv sync --active --locked
if not exist .env copy .env.example .env
```

Edit `backend/.env` locally and set:

```dotenv
GEMINI_API_KEY=your-own-key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Do not put a real key in `.env.example`, Git, terminal command arguments, or chat.
The model identifier is configurable; select a model available to your project
that supports structured output. See Google's
[model documentation](https://aistudio.google.com/docs/models).

As checked on December 7, 2026, the default is `gemini-3.5-flash-lite`, which
supports structured responses. Its listed standard rates are $0.30 input and
$2.50 output per million tokens. See
[3.5 Flash-Lite pricing](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite#pricing).
The cheaper `gemini-3.1-flash-lite` can be selected explicitly, but may return
temporary HTTP 503 errors under high demand. The still cheaper
`gemini-2.5-flash-lite` is restricted to previous users. See Google's
[2.5 Flash-Lite access notice](https://aistudio.google.com/docs/models/gemini-2.5-flash-lite).
Use the standalone model check below to verify access for your own key.
Free-tier requests are subject to project eligibility and quota. The application
does not automatically switch models after a failure. These are provider rates,
not measured costs or an evaluation of answer quality for this project.

Only `ask` uses Gemini. It sends your question and selected source snippets to
Google. Indexing, embeddings, and source search run locally apart from downloads.
Questions, prompts, and source contents are not logged by the application.

To check the configured Gemini model independently, run from `backend`:

```bat
..\.venv\Scripts\python.exe -m app.check_gemini
```

This makes a small plain-text request first, then a structured request using synthetic
code, validating output and source IDs. Each request gets at most two attempts
for temporary connection, timeout, or HTTP 408/500/502/503/504 errors. The check
stops if either phase fails (at most four API attempts total).
It requires internet and your key, but no Docker, repository
index, or embedding model. Normal API pricing and quota apply. A successful check
confirms basic connectivity and response format, not repository answer quality.
On an API rejection, this synthetic check shows a bounded provider diagnostic
with the key redacted. Normal repository questions never display raw provider errors.
Connection failures in the synthetic check also include a bounded, redacted
exception chain to distinguish DNS, TLS, proxy, and socket problems.

## Tests that do not require Docker or an API key

Run from `backend`:

```bat
..\.venv\Scripts\python.exe -m pytest -q
```

The suite uses local Git fixtures, offline model fixtures, Qdrant's local mode,
and a simulated HTTP transport for the real Gemini SDK. It does not make live
Gemini requests or measure real answer quality.

An optional real embedding check also does not require Docker or a Gemini key:

```bat
..\.venv\Scripts\python.exe -m app.check_embeddings
```

Pytest uses `.pytest-tmp-terminal` and `.pytest-cache-terminal` under `backend` to
avoid inaccessible shared Windows temporary directories. These are generated
test-only folders; pytest clears its dedicated base temporary folder each run.
Agent checks use separate directories. All are ignored by Git.

## Check the repository cache without Docker or Gemini

Run these commands from `backend`. The first command downloads the default
branch once. Repeat it to inspect the same commit offline. The second command
checks GitHub for changes. Both leave the active vector index untouched.

```bat
..\.venv\Scripts\python.exe -m app.check_clone https://github.com/pallets/itsdangerous --cache --sources
..\.venv\Scripts\python.exe -m app.check_clone https://github.com/pallets/itsdangerous --refresh --sources
```

Without either flag, `check_clone` still uses a temporary clone. Each persistent
cache contains a bare Git repository and the canonical repository URL. Git stores
the full shallow snapshot, including files excluded from embedding. Keep the
cache private and outside version control. Set `REPOSITORY_CACHE_DIR` to choose
a dedicated location. The app manages and replaces the contents of each
repository's cache directory.

Refreshes use the previous Git objects locally while fetching into a separate
directory. When the commit changes, Git packs the new snapshot, disconnects
it from the old one and checks that all required objects are available before
replacement. If a fetch fails, the command reports the error and the previous
snapshot remains available with `--cache`. A lock prevents concurrent replacement
while an import is using the cache. Allow space for both snapshots and temporary
Git files. The size limit applies per repository operation, with no global eviction.

## Start Qdrant before running any app.cli command

Open Docker Desktop and wait until its engine is running. From the project root:

```bat
docker compose up -d
docker compose ps
cd backend
..\.venv\Scripts\python.exe -m app.check_qdrant
```

Qdrant's dashboard is at <http://127.0.0.1:6333/dashboard>.

## Index and retrieve source

With Qdrant running, execute from `backend`:

```bat
..\.venv\Scripts\python.exe -m app.cli index https://github.com/pallets/itsdangerous
..\.venv\Scripts\python.exe -m app.cli search https://github.com/pallets/itsdangerous "How are signed values verified?"
```

Indexing reports its exact commit, file count, chunk count, and index version.
Repeated `index` commands reuse a complete compatible index without contacting
GitHub or re-embedding. If vectors are missing and the cached commit matches
the active record, RepoLume can regenerate them locally. A new import, a forced
rebuild, or an index rebuild without a matching cache checks the current default branch.
To fetch a newer commit and rebuild all embeddings explicitly:

```bat
..\.venv\Scripts\python.exe -m app.cli index https://github.com/pallets/itsdangerous --reindex
```

A new version becomes active only after all chunk writes and a count check
succeed. Failed versions are cleaned up when possible. Previous successful
versions remain stored until you explicitly prune them.

RepoLume checks the saved GitHub URL against the saved repository ID and
the requested repository before reusing an index or returning citations.
If the JSON record is damaged, try `repair` first. When no usable backup exists,
`index <url> --reindex` skips reading the old record and replaces it after
verification. The rebuild fetches the current default branch, so the commit may change.

Both `search` and `ask` accept up to 255 question tokens by default, including
special tokens. RepoLume counts them with the local embedding tokenizer before
retrieval. The number of characters per token varies. Shorten an oversized
question or split it into separate questions. Set `MAX_QUESTION_TOKENS` to
lower the limit. A smaller embedding model input limit takes precedence.
Older `.env` files with `MAX_QUESTION_CHARS` still impose that additional limit.
These question limits do not affect chunk sizes or Gemini's response length.

## Update an existing index

From `backend` with Docker Desktop and Qdrant running, use the same repository URL
as the initial index. Only `ask` needs Gemini. CLI timings on stderr exclude model loading.

```bat
..\.venv\Scripts\python.exe -m app.cli update https://github.com/pallets/itsdangerous
```

Each new active record stores an accepted-file manifest keyed by path. Each
entry contains a Git blob ID, byte size and language. The first update of an
older index scans the source once to create the manifest. If its commit is
unchanged, RepoLume checks the old chunks against the source, keeps the version
and generates zero embeddings. Later updates skip the scan on an unchanged commit.

On changed commits, Git checks the current file tree. Identical files can reuse
their prior chunks, including a move to a different path in the same language.
The change summary pairs exact-content renames. A move with edits can appear as
a deletion and an addition. New and modified content passes through the normal
filters and chunker. Only new chunk hashes require embedding. Removed files
disappear from the newly published version, and citations use the new commit.
An empty result or incompatible model configuration stops the update.

The update reads the prior version's vectors and writes a complete new version
to Qdrant. Allow memory for the prior chunks and vectors and disk space for both
versions. Git transfer size depends on the remote and repository history.

## Recover metadata or preview cleanup

```bat
..\.venv\Scripts\python.exe -m app.cli repair https://github.com/pallets/itsdangerous
..\.venv\Scripts\python.exe -m app.cli prune https://github.com/pallets/itsdangerous
```

After activation, RepoLume saves the record in a separate Qdrant collection.
Running `index` on a complete index also creates or refreshes this backup.
If a backup write fails, the local index stays active. Retry with `index`.
The backup shares the Docker volume with the vectors. Losing that volume loses
both. The checksums help detect accidental damage.

`repair` checks the saved repository identity, model configuration, source
metadata, vector dimensions and counts before restoring missing or corrupted
local JSON. It refuses to replace a valid but conflicting local record.
It requires the cached embedding model and Qdrant and makes no GitHub request.

`prune` previews inactive versions and their chunk counts for the specified
repository. Only append `--apply` after checking the preview. That deletes all
currently inactive versions for that repository, including abandoned partial
versions. The local record and backup must agree. Use one shared index state
directory per Qdrant collection so all local writers use the same locks.

## Ask a grounded question

Qdrant must be running, the repository must already be indexed, and Gemini must
be configured in `.env`:

```bat
..\.venv\Scripts\python.exe -m app.cli ask https://github.com/pallets/itsdangerous "How are signed values verified?"
..\.venv\Scripts\python.exe -m app.cli ask https://github.com/pallets/itsdangerous "How are signed values verified?" --json
```

The response contains `answer`, `citations`, `index_version`, and
`insufficient_evidence`. JSON responses go to stdout; status messages go to stderr.
Each citation contains an evidence ID, path, line range, indexed commit SHA, and
server-generated GitHub permalink. Gemini is never allowed to supply those
locations itself. Invalid citation IDs or incomplete output withhold the answer.

If no source passes context selection, the application abstains without calling
Gemini. Gemini can also mark evidence insufficient. Test an answerable question
and a question whose answer you have checked is absent from the indexed source.
Do not interpret similarity scores as probabilities or calibrated confidence.

## Verify persistence after a Docker restart

From the project root, with Docker Desktop running:

```bat
docker compose restart qdrant
cd backend
..\.venv\Scripts\python.exe -m app.check_qdrant
..\.venv\Scripts\python.exe -m app.cli index https://github.com/pallets/itsdangerous
```

Wait for Qdrant to respond if it is still starting. The index command should
report reuse with the same commit and version. Then run `search` or `ask` again.
Ordinary container restarts preserve the named Docker volume.

## Storage and configuration

| Data | Default location |
|---|---|
| Vectors, source chunks, and retrieval metadata | Docker volume `repomind_qdrant_storage`, mounted at `/qdrant/storage` |
| Active CLI index records and manifests | `backend/data/indexes` |
| Latest successful metadata backup | Qdrant collection `repomind_chunks_metadata` by default |
| Embedding model cache | `backend/data/embedding-models` |
| Cached Git snapshots | `backend/data/repositories/<repo_id>/repository.git` |
| Temporary clone checks | OS temporary storage, removed after processing |
| Local secrets and settings | `backend/.env`, ignored by Git |

`.env.example` documents size, file-count, chunk-count, timeout, context, model,
and retrieval settings. `MAX_CONTEXT_CHARS` bounds serialized source evidence,
not Gemini tokens. The similarity cutoff is a provisional heuristic.

## Troubleshooting and current limits

- Qdrant connection failure: start Docker Desktop and `docker compose up -d`.
- Incompatible vector collection: select a new `QDRANT_COLLECTION`; existing
  collections are not silently recreated or erased.
- Index configuration changed: run `index ... --reindex` when intentional.
- Gemini authentication/model/quota failure: check the local key, model access,
  and project quota. Each request has a timeout and at most one retry for a
  transient connection/timeout or HTTP 408/500/502/503/504 failure. Retry status
  goes to stderr. Authentication, schema, quota, certificate, and OS permission
  failures are not automatically retried. Transport errors identify their type
  without printing keys, request URLs, or repository contents. SDK retries are
  disabled so retries cannot multiply underneath the application limit.
  The Gemini client explicitly uses HTTPX so production requests and offline
  transport tests use the same exception classes. TLS verification stays enabled
  and environment proxy/certificate settings are respected.
- Invalid Gemini citations or incomplete JSON: no partial answer is displayed.
- Offline embeddings after the model is cached: set
  `EMBEDDING_LOCAL_FILES_ONLY=true` in `.env`.

Only public HTTPS GitHub repository URLs are accepted. Only supported Python,
JavaScript, TypeScript, and Markdown files are indexed. Repository code is not executed.
Secret/generated-file detection is heuristic and can miss patterns or exclude
harmless examples. Citations are checked mechanically, but valid citations alone
do not prove that a claim follows from the code; manual faithfulness evaluation
is still needed. Prompt instructions reduce repository prompt-injection risk
but do not establish a complete defense. This CLI is intended for local use.

Automated persistence is tested with local Qdrant. Real Gemini answers,
abstention behavior, and the Docker-restart demo require the live checks above.
No retrieval-accuracy, latency, or cost claims have been measured yet.
