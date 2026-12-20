# doc-ingest CLI specification

Source of truth: `doc_ingest/cli.py` (click definitions), `doc_ingest/core/config.py` (environment variables) and
`tests/test_cli.py` (exit codes). The console script is `doc-ingest = "doc_ingest.cli:main"`
(`pyproject.toml`).

## Global

```
doc-ingest [-v|--verbose] COMMAND [ARGS]...
```

| Option | Default | Description |
|--------|---------|-------------|
| `-v`, `--verbose` | off | Set the `core`, `ingest`, `cli` and `__main__` loggers to DEBUG (INFO otherwise). The root logger stays at WARNING so third-party libraries (httpx, qdrant_client) stay quiet. The `httpx` and `httpcore` loggers are pinned to WARNING even with `-v` or an INFO root, because httpx logs the raw request URL (query, userinfo) at INFO (#438). Logs go to stderr. |

On start-up (except when `--help` is requested) the group callback loads settings
(`doc_ingest.core.config.get_settings()`), which reads `.env` via `python-dotenv` and validates values.
An invalid value (for example `EMBED_BATCH=0`) aborts with `Error: invalid configuration: ...`
and a non-zero exit code. `COMMAND --help` works even with an invalid configuration.

## Commands

### `arxiv URL`

Ingest an arxiv paper or a tech blog post into the `research` collection.

| Argument / option | Default | Description |
|-------------------|---------|-------------|
| `URL` (required) | - | HTTPS URL. Checked with `doc_ingest.core.url_guard.assert_safe_url` (https only, public addresses only) before anything is fetched. An arxiv `abs`/`pdf` URL is ingested as a paper; any other URL as a blog post. |
| `--tags TEXT` | `""` | Comma-separated tags (`forge,fluxion`); blank items are dropped. |
| `--allow-cloud` | off | Allow summarising a blog post whose URL carries a query (signed-URL token) or userinfo with Anthropic when the local LLM fails. Default is local only for those. A plain blog URL and arxiv papers are public and may use the Anthropic fallback. |

### `design [FILE]`

Ingest design docs (`CLAUDE.md`, `AGENTS.md`, `docs/*.md`, `adr/*.md`, `ADR/*.md`) into the
`design` collection. Distillation is local-LLM only. Files under a directory named
`node_modules`, `vendor`, `third_party`, `.venv`, `venv`, `site-packages` or `.git` are never
design docs (also rejected when given as FILE).

| Argument | Default | Description |
|----------|---------|-------------|
| `FILE` (optional) | none | With a file: ingest just that file (a path containing a `..` component is rejected with a warning and counts as one failure (#473); a path below a directory symlink is rejected when a real repo (a `.git` not behind a symlink) encloses the link, but accepted, with the linked repo's `.git` as its root, when the only `.git` is behind the link (a repo root that is itself a symlink is not penalised, #466); validated by `doc_ingest.core.path_guard.assert_safe_path`, then by the same target test as the hook mode: a file that is not a design doc is skipped with a warning and counts as one failure). Without: ingest the matching files changed in the last commit (git post-commit hook mode). |

### `notes [FILE]`

Ingest curated Obsidian vault notes (`10-projects/`, `20-areas/`, `30-resources/`, `.md` only)
into the `notes` collection. Distillation is local-LLM only. `FILE` behaves as for `design`: it must also be a `.md` under one of the three directories (judged relative to its git repo root, or to the base directory outside a repo), so `00-inbox/` and `90-daily/` stay out even when named explicitly.

### `sync`

Sync the external API docs listed in `sources/external.yaml` into `external-docs`
(ETag-based freshness check).

| Option | Default | Description |
|--------|---------|-------------|
| `--force` | off | Skip the ETag check and re-ingest all sources. |
| `--dry-run` | off | Show what would be ingested without writing (no Qdrant writes, no source-state write-back, no Discord notification). |

### `search QUERY`

Semantic search. Needs the embedding service and Qdrant.

| Argument / option | Default | Description |
|-------------------|---------|-------------|
| `QUERY` (required) | - | Query text (embedded with mode `search`). |
| `--collection` | `external-docs` | One of `external-docs`, `research`, `design`, `notes`. |
| `--limit` | `5` | Number of results, integer 1-100. |
| `--nugget` | off | Replace each chunk with its BM25-ranked nugget sentences. |
| `--nugget-k` | `3` | Sentences per chunk when `--nugget` is set; integer >= 1. |

Prints `No results found.` when nothing matches. Otherwise each hit shows score, origin
(URL or path), `trust`, optional `section` and a 200-character preview. C0/C1 control characters
in payload values are stripped before printing.

### `list`

List Qdrant collections with point count and last ingest time (`No collections found.` if none).

### `pdf PATH`

Ingest a PDF into the `research` collection. `PATH` is a local path or, in the implementation
(`doc_ingest/ingest/pdf.py`), an `http...` URL (downloaded through `doc_ingest.core.url_guard.safe_download`); the
help text only mentions local files.

A PDF that cannot be opened or read (corrupt, empty, encrypted, or a page whose text extraction
raises) becomes the one-line error `Error: PDF を開けません: ...` (exit code 1). A PDF with zero
pages, or with no extractable text, is not a failure: only a `no text extracted` warning is logged,
nothing is written, and the exit code is `0`.

| Argument / option | Default | Description |
|-------------------|---------|-------------|
| `PATH` (required) | - | Local PDF path or URL. |
| `--tags TEXT` | `""` | Comma-separated tags. |
| `--allow-cloud` | off | Allow summarising a *local* PDF, or a URL carrying a query (signed-URL token) or userinfo (in the input URL or in any redirect target), with Anthropic when the local LLM fails. Default is local only for those. A plain URL (no query, no userinfo; a fragment alone does not count) is treated as public and may use the Anthropic fallback. |

## Help output

Captured with `uv run python -m doc_ingest.cli ...` (the installed `doc-ingest` console script could not
be spawned by `uv run doc-ingest` in the checkout used to write this, because the package was
not installed there; the Usage line therefore shows `python -m doc_ingest.cli`). Nothing connecting to Qdrant or
the embedding service was run.

```
$ uv run python -m doc_ingest.cli --help
Usage: python -m doc_ingest.cli [OPTIONS] COMMAND [ARGS]...

Options:
  -v, --verbose  Enable DEBUG logging
  --help         Show this message and exit.

Commands:
  arxiv   Ingest an arxiv paper or tech blog post.
  design  Ingest design docs (CLAUDE.md / ADR / docs/).
  list    List Qdrant collections with point counts and last ingest time.
  notes   Ingest curated Obsidian vault notes...
  pdf     Ingest a local PDF file into the research collection.
  search  Search ingested documents by semantic similarity.
  sync    Sync external API docs (ETag-based freshness check).
```

```
$ uv run python -m doc_ingest.cli search --help
Usage: python -m doc_ingest.cli search [OPTIONS] QUERY

  Search ingested documents by semantic similarity.

Options:
  --collection [external-docs|research|design|notes]
                                  Qdrant collection to search
  --limit INTEGER RANGE           Number of results (1-100)  [default: 5;
                                  1<=x<=100]
  --nugget                        Extract BM25 nugget sentences instead of
                                  full chunks
  --nugget-k INTEGER RANGE        Sentences per chunk when --nugget  [default:
                                  3; x>=1]
  --help                          Show this message and exit.
```

```
$ uv run python -m doc_ingest.cli pdf --help
Usage: python -m doc_ingest.cli pdf [OPTIONS] PATH

  Ingest a local PDF file into the research collection.

Options:
  --tags TEXT    Comma-separated tags
  --allow-cloud  Allow summarising a local PDF with Anthropic when the local
                 LLM fails (default: local only)
  --help         Show this message and exit.
```

```
$ uv run python -m doc_ingest.cli notes --help
Usage: python -m doc_ingest.cli notes [OPTIONS] [FILE]

  Ingest curated Obsidian vault notes (10-projects/20-areas/30-resources).
  Runs changed files when called from git hook.

Options:
  --help  Show this message and exit.
```

`arxiv`, `design`, `sync` and `list` `--help` outputs follow the same shape and list exactly
the options in the tables above.

## Environment variables

Loaded once by `doc_ingest.core.config.load_settings()` (`.env` through `python-dotenv`, then
`os.environ`) into a frozen `Settings` object; modules call `get_settings()`. `.env.example`
is the template for local setup. Integer/float values that do not parse, or violate the
minimums below, abort start-up.

| Variable | Default | Purpose | Read by |
|----------|---------|---------|---------|
| `EMBED_URL` | `http://localhost:9092/embed/batch` | Primary HTTP embedding endpoint. | `doc_ingest/core/embedding.py` |
| `EMBED_FALLBACK_URL` | empty (none) | Secondary endpoint used when the primary is unreachable or answers 501. | `doc_ingest/core/embedding.py` |
| `EMBED_API_KEY` | unset | Sent as `X-API-Key` when set. | `doc_ingest/core/embedding.py` |
| `EMBED_COLLECTION` | `sessions` | `collection` field of the embedding request (model routing on the service side). | `doc_ingest/core/embedding.py` |
| `EMBED_TIMEOUT` | `180` (seconds, finite and > 0) | HTTP timeout per embedding request. | `doc_ingest/core/embedding.py` |
| `EMBED_BATCH` | `16` (>= 1) | Max texts per embedding POST. | `doc_ingest/core/embedding.py` |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint. | `doc_ingest/core/qdrant.py` |
| `QDRANT_API_KEY` | unset | Qdrant API key (unauthenticated when unset). | `doc_ingest/core/qdrant.py` |
| `LOCAL_LLM_URL` | `http://localhost:8080` | llama-server base URL (`/v1/chat/completions`). | `doc_ingest/core/distiller.py` |
| `LOCAL_LLM_MODEL` | empty | `model` field of the request; omitted when empty. | `doc_ingest/core/distiller.py` |
| `LOCAL_LLM_TIMEOUT` | `120` (seconds, finite and > 0) | Local LLM request timeout. | `doc_ingest/core/distiller.py` |
| `LOCAL_LLM_MAX_TOKENS` | `1500` (>= 1) | `max_tokens` for local distillation. | `doc_ingest/core/distiller.py` |
| `ANTHROPIC_API_KEY` | empty | Enables the Anthropic fallback (public sources only). | `doc_ingest/core/distiller.py` |
| `ANTHROPIC_MODEL` | `claude-haiku-4-5-20251001` | Model for the fallback. | `doc_ingest/core/distiller.py` |
| `DISTILL_WORKERS` | `1` (>= 1) | Threads distilling chunks of one file. | `doc_ingest/core/ingest_pipeline.py` |
| `SYNC_WORKERS` | `4` (>= 1) | Threads fetching sources in `sync`. | `doc_ingest/ingest/external.py` |
| `DISCORD_WEBHOOK_URL` | empty | Sync summary notification target (the URL is a credential). | `doc_ingest/ingest/external.py` |
| `MAX_CHUNKS_PER_DOC` | `1000` (>= 1) | Chunk cap per document. | `doc_ingest/core/chunker.py` (`cap_chunks`) |
| `MAX_LOCAL_BYTES` | `10485760` (>= 1) | Largest local file read (design/notes markdown, local PDF). | `doc_ingest/core/ingest_pipeline.py`, `doc_ingest/ingest/pdf.py` |
| `MAX_DOWNLOAD_BYTES` | `52428800` (>= 1) | Default cap for `safe_get` / `safe_download` bodies. | `doc_ingest/core/url_guard.py` |
| `DOC_INGEST_BASE_DIR` | empty (current directory) | Root that `design`/`notes` FILE arguments must stay inside. | `doc_ingest/core/path_guard.py` |
| `EMBED_BACKEND` | - | Ignored (a warning is logged if set); the ONNX backend was removed. | `doc_ingest/core/config.py` |

`doc_ingest/core/doc_key.py` also reads `os.environ`, but only to strip `GIT_*` variables before calling git.

## Exit codes

| Command | Behaviour (from code and `tests/test_cli.py`) |
|---------|-----------------------------------------------|
| all, on success | `0`. |
| all, invalid configuration | non-zero (`Error: invalid configuration: ...`), except `--help`. |
| `design`, `notes` | `1` when `ingest_*` reports one or more failed files (a file that raised, or a FILE that is not a target of the collection); message `N file(s) failed, M chunk(s) skipped (distill failed; old points kept); see warnings above`. A run whose only failures are chunks skipped because distillation failed (`IngestResult.chunks_skipped`; the chunk keeps its old point) exits `0` and prints `warning: N file(s) failed, M chunk(s) skipped ...` to stderr. `0` when nothing failed or nothing changed. The git hooks keep `\|\| true`. |
| `design`, `notes` (embedding failure) | When every embedding URL answers with an HTTP error, the per-file warning (`failed to ingest PATH: EmbeddingError: ...`) carries the status line with the URL's userinfo, query and fragment dropped (#431); the file counts as failed. |
| `design`, `notes` with a FILE outside the allowed base | `PermissionError` becomes `Error: 読み込みが許可されていません: ...` (exit code 1, no traceback; #447). |
| `arxiv` | Unsafe URL (not https, private address): usage error (click `BadParameter`, exit code 2). A name that cannot be resolved (`ResolveError`, an `httpx.RequestError`) is not an unsafe URL: `Error: ResolveError: ...`, exit code 1. `ValueError` from ingestion (bad arxiv id, not found, no extractable body): `Error: ...`, exit code 1. `httpx.HTTPStatusError`: status line without the query. `DistillError`, `EmbeddingError`, `httpx.RequestError` and `xml.etree.ElementTree.ParseError`: `Error: ...` (exit code 1; URLs in the message are redacted by `redact_urls`; `RequestError` / `ParseError` are prefixed with the type name; the traceback is logged only with `-v`). Other exceptions propagate as a traceback. |
| `pdf` | `FileNotFoundError`, `UnsafeURLError`, `PermissionError` and `ValueError` (e.g. a malformed URL, or a PDF that cannot be opened: corrupt, empty, not a PDF, or encrypted, reported as `Error: 入力が不正です: PDF を開けません: ...`; URLs in the message are redacted) become `Error: ...` (exit code 1). `DistillError`, `EmbeddingError`, `httpx.RequestError` and `ParseError` are handled as for `arxiv`. Other exceptions propagate. |
| `sync` | `1` when `sync_external` returns a non-zero count of failed sources (`FetchResult.failed`: fetch failure, write failure or an exception while fetching); message `N source(s) failed (see warnings above)`. Failed sources are also logged, recorded as `failed_at` in the state file and listed in the Discord summary. A source skipped because it is unchanged (`FetchResult.skipped`, e.g. ETag match) is not a failure, and `--dry-run` does not make a run fail unless a fetch failed. `0` otherwise. Unhandled exceptions give a traceback. |
| `search` | `DistillError`, `EmbeddingError`, `httpx.RequestError` and `ParseError` are handled as for `arxiv` (`Error: ...`, exit code 1, no traceback). When every embedding URL answers with an HTTP error, `EmbeddingError` carries the status line with the URL's userinfo, query and fragment dropped (#431). Other errors (e.g. Qdrant connection errors) propagate as a traceback. |
| `list` | No special handling; connection errors propagate as a traceback. |

## 日本語要約

- コマンド: `arxiv URL [--tags] [--allow-cloud]`、`design [FILE]`、`notes [FILE]`、`sync [--force] [--dry-run]`、`search QUERY [--collection] [--limit 1-100 既定5] [--nugget] [--nugget-k 既定3]`、`list`、`pdf PATH [--tags] [--allow-cloud]`。グローバルは `-v/--verbose`(自パッケージのみ DEBUG)。
- `design` / `notes` は FILE 省略時に直近コミットの変更ファイルを取り込む(git フック用)。蒸留はローカル LLM のみ。FILE は `doc_ingest/core/path_guard.py` で `DOC_INGEST_BASE_DIR`(既定は cwd)配下に制限され、さらにフック経由と同じ対象判定(design は `CLAUDE.md` 等のパターン、notes は 3 ディレクトリ配下の `.md`)を通る。外れたファイルは警告を出して取り込まず、失敗 1 件として数える(終了コード 1)。
- `pdf` は実装上 URL も受け付けるが help 文はローカル PDF のみ。`--allow-cloud` はローカル PDF と、query(署名付き URL)または userinfo を持つ URL の要約失敗時に Anthropic へ送ることを許可する(既定は送らない)。query も userinfo も無い URL(リダイレクト先も同様)は公開扱い。リダイレクト先が query / userinfo 付きなら非公開扱い(fragment のみは公開扱い)。
- 終了コード: `design` / `notes` は取り込みに失敗した**ファイル**が 1 件以上なら 1(蒸留に失敗して旧 point を残したチャンクは「スキップ」として別に数え、警告のみで 0)。`arxiv` の不正 URL は usage エラー(2)、取り込み時の `ValueError` は 1。`pdf` の `FileNotFoundError` / `UnsafeURLError` / `PermissionError` / `ValueError`(壊れた・空・暗号化された PDF を含む)は 1。`design` / `notes` の base 外 FILE はトレースバックでなく 1 行のエラーで 1。`sync` は失敗ソース(取得失敗・書き込み失敗・例外)が 1 件以上なら 1(ETag 一致などの skipped は失敗ではない。`failed_at` と Discord 通知にも残る)。
- 環境変数は上の表の通り(`doc_ingest/core/config.py` が `.env` と環境から一括で読み、不正値は起動時に失敗)。
- `uv run doc-ingest --help` は検証環境では起動できなかったため、出力は `uv run python -m doc_ingest.cli --help` のもの(Usage 行が `python -m doc_ingest.cli`)。
