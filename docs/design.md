# doc-ingest design

## English

doc-ingest turns external API docs, own design docs, curated notes, arxiv papers, blog posts and
PDFs into vectors in [Qdrant](https://qdrant.tech/), so RAG / assistant tools can search them.
See [docs/spec/cli.md](spec/cli.md) for the command reference and
[docs/adr/README.md](adr/README.md) for recorded decisions.

### Layout and responsibilities

| Path | Responsibility |
|------|----------------|
| `doc_ingest/cli.py` | click entry point (`doc-ingest`). Parses arguments, validates arxiv URLs, maps failures to exit codes, prints search results (control characters stripped). Holds no ingest logic. |
| `doc_ingest/core/` | Shared building blocks, no source-specific knowledge. `config.py` (one frozen `Settings` from `.env`/environment), `schema.py` (collection names, payload shape, origin lookup), `chunker.py` (markdown and plain-text chunking, per-document chunk cap), `distiller.py` (LLM summarisation), `embedding.py` (HTTP embedding with fallback and retry), `qdrant.py` (thin client: upsert, search, `replace_points`), `ingest_pipeline.py` (shared flow for design/notes), `path_guard.py` / `doc_key.py` / `url_guard.py` (input safety and identity), `html.py`, `git.py`, `ids.py`, `retry.py`, `redact.py`, `nugget.py` (BM25 sentence extraction for `search --nugget`). |
| `doc_ingest/ingest/` | One module per source: `external.py` (sync), `design_docs.py`, `notes.py`, `arxiv.py`, `pdf.py`. Each decides what to fetch, how to chunk, which distiller to use and which collection to write. |
| `sources/` | `external.yaml`: the list of external doc URLs (type, `check_interval`, tags, optional `render`). Run state (ETag, last sync, failure time) is kept in `sources/external.state.yaml`, which is not tracked. |
| `scripts/` | Operational shell/Python helpers: git hook installers (`install-hooks.sh`, `install-precommit.sh`), `migrate_doc_keys.py` (one-off migration after #216), `precommit-metrics/` (hook result logging), `systemd/` and a deploy script for a self-hosted setup. |
| `tests/` | pytest suite (network and services mocked). |
| `errors/` | Notes on past failures (system / tooling). |
| `docs/` | Specification (`spec/`), this document and ADRs (`adr/`). |

### Data flow

```mermaid
flowchart LR
  CLI[doc_ingest/cli.py] --> EXT[doc_ingest/ingest/external.py]
  CLI --> DES[doc_ingest/ingest/design_docs.py]
  CLI --> NOT[doc_ingest/ingest/notes.py]
  CLI --> ARX[doc_ingest/ingest/arxiv.py]
  CLI --> PDF[doc_ingest/ingest/pdf.py]
  DES --> PIPE[doc_ingest/core/ingest_pipeline.py]
  NOT --> PIPE
  EXT --> CHK[doc_ingest/core/chunker.py]
  PIPE --> CHK
  PDF --> CHK
  CHK --> DIS[doc_ingest/core/distiller.py]
  ARX --> DIS
  PDF --> DIS
  PIPE --> DIS
  DIS --> QD[doc_ingest/core/qdrant.py]
  EXT --> QD
  QD --> EMB[doc_ingest/core/embedding.py]
```

Edges that leave the process: `doc_ingest/core/distiller.py` calls a local llama-server and, only for
public sources, Anthropic; `doc_ingest/core/embedding.py` calls the HTTP embedding service;
`doc_ingest/core/qdrant.py` calls Qdrant; `doc_ingest/ingest/external.py`, `doc_ingest/ingest/arxiv.py` and `doc_ingest/ingest/pdf.py`
fetch over HTTPS through `doc_ingest/core/url_guard.py`.

The flow differs per source:

| Source | Fetch | Chunk | Distil | Write |
|--------|-------|-------|--------|-------|
| `external` (`sync`) | HTTPS via `safe_get` (optionally through the Jina reader when `render: true`), ETag / `If-None-Match`, HTML to markdown | `chunk_markdown`, sections capped at 300 tokens | none: raw chunks are embedded (public documents) | `replace_points` keyed on `source_url` |
| `design`, `notes` | local `.md` files: the FILE argument, or files changed in the last commit (`design` skips anything under `node_modules`, `vendor`, `third_party`, `.venv`, `venv`, `site-packages` or `.git`) | `chunk_markdown` | per chunk, local LLM only; a failed chunk is skipped | `replace_points` keyed on `file_path`; ids of failed chunks are kept (`keep_extra_ids`) |
| `arxiv` | arXiv API (+ first part of the PDF), or a blog page | none: one point per paper/page | whole abstract/body in one call (local, then Anthropic) | plain `upsert` (point id derived from the arxiv id or URL) |
| `pdf` | local file or HTTPS URL | `chunk_text` | per chunk, local LLM; Anthropic fallback only for plain URLs (no query / userinfo / path token) or with `--allow-cloud`; a `DistillError` is not caught per chunk | `replace_points` keyed on `doc_id` |

`replace_points` (doc_ingest/core/qdrant.py) fetches the old point ids, upserts the new points (embedding
happens inside `upsert`), and only then deletes old ids that are not in the new set, so a failed
distillation, embedding or upsert leaves the previous data in place. Point ids are deterministic
(`doc_ingest/core/ids.py`, SHA-256 based), so re-ingesting overwrites instead of duplicating.

### External dependencies

- Qdrant (vectors, size 768, cosine; `ingested_at` datetime index created with the collection).
- An HTTP embedding service (`EMBED_URL`, optional `EMBED_FALLBACK_URL`) that serves
  multilingual-e5-base style vectors and applies the `passage:` / `query:` prefix from the request `mode`.
  A 200 response is validated (JSON, `vectors` list, one 768-dim vector per text); a malformed one
  raises `EmbeddingError`, is not retried, and moves on to the fallback URL.
- A local llama-server (OpenAI-compatible `/v1/chat/completions`) for distillation.
- Anthropic API (optional, `ANTHROPIC_API_KEY`) as distillation fallback for public sources.
- Jina reader (`https://r.jina.ai/`) for JavaScript-rendered external sources marked `render: true`.
- Discord webhook (optional) for the sync summary.
- Python libraries: click, httpx, qdrant-client, pymupdf, tiktoken, anthropic, ruamel.yaml,
  trafilatura, python-dotenv (see `pyproject.toml`).

### Key constraints and why

- **Private sources never go to Anthropic.** `design` and `notes` call the distiller with
  `local_only=True`; if the local LLM fails the chunk raises `DistillError`. A local PDF, or a PDF URL
  with a query (signed token), userinfo or a token in the path (`is_private_url`), is also local-only unless `--allow-cloud` is given. Reason: those documents may hold private content.
- **A failed distillation never falls back to raw text.** Distilled chunks that fail are skipped,
  not embedded as the original text (`doc_ingest/core/distiller.py` raises `DistillError`; empty summaries are
  rejected). The exception is `external` sync, which by design embeds raw public documentation
  chunks without distillation. Existing points of a chunk that failed are kept, so a temporary
  outage does not lose data.
- **Untrusted documents.** Ingested text is wrapped in `<document>` tags with an instruction not to
  follow it, and repeated after the document (prompt-injection mitigation, not a guarantee).
  Each point stores a `trust` value (`internal` for design/notes, `external` otherwise) and
  `search` shows it.
- **Path checks for local markdown.** `doc_ingest/core/path_guard.py` (`assert_safe_path`) restricts the
  `design` / `notes` FILE argument to `DOC_INGEST_BASE_DIR` (default: current directory). It is not
  applied to `pdf`. In the ingest pipeline, a file that is a symlink or resolves outside its git
  repo (`doc_ingest/core/doc_key.py` `escapes_repo`) is not read; its points are removed instead.
- **Document identity.** `doc_ingest/core/doc_key.py` keys documents as `<repo>/<path-in-repo>` (repo = main
  working tree name, so worktrees agree) so two repos' `CLAUDE.md` do not collide and hook runs
  (relative paths) match manual runs (absolute paths). `scripts/migrate_doc_keys.py` cleans points
  written before this scheme. `file_path` (display) stays `<repo>/<path-in-repo>`, but the point id
  is `make_id("<repo_id>:<rel_path>:<chunk>")` (#410): `repo_id` = first 12 hex of the root commit
  SHA, `rel_path` = path inside the repo (both also stored in the payload). Renaming the checkout
  directory keeps the ids, and two repos with the same directory name get different ids.
  `replace_points` finds the old points of a document by (`repo_id`, `rel_path`) or, for points
  written before the migration, by `file_path` with no `repo_id` (so deploying this before or after
  `migrate_repo_id.py` does not duplicate points); a chunk whose distillation failed keeps both its
  new and its legacy id. Without a `repo_id` (shallow clone, no commit, outside git) the id is
  `make_id("<key>:<chunk>")` and points are matched by `file_path` only. A symlink (including
  a dangling one) is removed by its own, unresolved key (`lexical_doc_key`), never its target's.
- **URL checks.** `doc_ingest/core/url_guard.py` allows only `https` and only hosts whose every resolved
  address is globally routable (private, loopback, link-local, CGNAT, multicast, reserved, Teredo
  and NAT64 are refused). `safe_get` / `safe_download` re-check every redirect hop (max 5), connect
  only to addresses validated at connect time (prevents DNS rebinding), ignore proxy environment
  variables, and cap the body size (`MAX_DOWNLOAD_BYTES`). A name that cannot be resolved raises
  `ResolveError` (an `httpx.ConnectError`, not an `UnsafeURLError`): `external` sync retries it up
  to `MAX_RETRIES` times and logs `resolve failed`, not `blocked`.
- **Size limits.** `MAX_CHUNKS_PER_DOC`, `MAX_LOCAL_BYTES`, `MAX_DOWNLOAD_BYTES` bound the work an
  oversized or hostile input can cause.
- **Secrets stay out of logs.** `doc_ingest/core/redact.py` strips URLs from exception text (a Discord webhook
  token once leaked this way); `.env` is parsed, never `source`d, by the hook scripts.
- **Embedding limits.** The e5 model has a 512-token window, so chunk sizes are capped (300 tokens
  for external docs) and embeddings are sent in batches (`EMBED_BATCH`).
- **Exit codes.** `design` / `notes` exit 1 when a file failed and `sync` exits 1 when a source failed, so
  callers (cron, CI) can notice; chunks skipped because distillation failed only warn. The git hooks
  deliberately ignore it (`|| true`). See [spec/cli.md](spec/cli.md).
- **Migrating to `repo_id` (#410).** `doc_ingest.core.doc_key.repo_root_id` gives the
  first 12 hex of the root commit SHA (None for shallow/no-commit/non-git); ingest uses it for point
  ids (see Document identity). New id = `make_id("<repo_id>:<rel_path>:<chunk>")`, and the script
  also writes `rel_path`. To move existing points: (1) `scripts/migrate_repo_id.py <repo paths...>` (dry-run, the
  default); (2) read the counts and the reported names/points; (3) a human decides, then re-run
  with `--apply`. It upserts the new id with the vector, then deletes the old id; re-runs are no-ops.
  The script prints the Qdrant host (userinfo/query/fragment stripped) and the per-collection target
  count first. **Order for production `--apply`:** an ingest by the pre-#410 code running between
  `--apply` and the deploy undoes the move (old `replace_points` matches on `file_path` only, so
  migrated points are deleted as stale and re-created under old ids; chunks whose distillation
  failed are lost). With the new code deployed, either order is safe. So: (a) stop the git hooks
  and cron; (b) dry-run, check host and counts; (c) deploy the new code and `--apply` in either order;
  (d) re-run the dry-run and confirm every collection shows target 0 (report-only and skipped
  points are still counted in target and are left untouched, so target stays above 0 while they
  remain; read those as the leftovers, not as a failed move); (e) re-enable hooks and cron.

---

## 日本語

doc-ingest は、外部 API ドキュメント・自前の設計ドキュメント・ノート・arxiv 論文・ブログ・PDF を Qdrant のベクトルとして登録し、RAG やアシスタントから検索できるようにします。コマンドは [docs/spec/cli.md](spec/cli.md)、設計判断は [docs/adr/README.md](adr/README.md) を参照してください。

### ディレクトリごとの責務

| パス | 責務 |
|------|------|
| `doc_ingest/cli.py` | click のエントリポイント。引数の処理、arxiv URL の検査、終了コードへの対応、検索結果の表示(制御文字を除去)。取り込みロジックは持たない。 |
| `doc_ingest/core/` | 取り込み元に依存しない共通部品。設定(`config.py`)、コレクション名と payload(`schema.py`)、チャンク分割(`chunker.py`)、要約(`distiller.py`)、埋め込み(`embedding.py`)、Qdrant クライアント(`qdrant.py`)、design/notes の共通フロー(`ingest_pipeline.py`)、入力検査(`path_guard.py` / `doc_key.py` / `url_guard.py`)、その他(`html.py` `git.py` `ids.py` `retry.py` `redact.py` `nugget.py`)。 |
| `doc_ingest/ingest/` | 取り込み元ごとのモジュール(`external.py` `design_docs.py` `notes.py` `arxiv.py` `pdf.py`)。何を取得し、どう分割し、どの要約を使い、どのコレクションに書くかを決める。 |
| `sources/` | `external.yaml`: 外部ドキュメントの URL 一覧。実行状態(ETag・最終同期・失敗時刻)は追跡対象外の `external.state.yaml` に保存される。 |
| `scripts/` | 運用用スクリプト。git フックの導入、キー移行(`migrate_doc_keys.py`)、フック結果の記録、systemd・デプロイ用。 |
| `tests/` `errors/` `docs/` | テスト、過去の障害メモ、仕様・設計・ADR。 |

### データの流れ

上の mermaid 図のとおり、取得 → チャンク → 蒸留 → 埋め込み → Qdrant への upsert / 置換 の順に流れます。ソースごとの違いは上の表を参照してください。要点は次のとおりです。

- `external`(sync)は蒸留せず生チャンクを埋め込む(公開ドキュメントのため)。
- `design` はパスのどこかに `node_modules` / `vendor` / `third_party` / `.venv` / `venv` / `site-packages` / `.git` があるファイルを対象外にする(`--file` 指定でも拒否。サブモジュールは判定しない)。
- `design` / `notes` はチャンクごとにローカル LLM のみで要約し、失敗したチャンクは埋め込まず、旧 point も消さない(`keep_extra_ids`)。
- `arxiv` はチャンク分割せず 1 件 1 point を upsert する。
- `pdf` は `chunk_text` で分割し、`doc_id` 単位で置換する。
- `replace_points` は「旧 id を取得 → upsert → 新しい集合に無い旧 id を削除」の順で、途中で失敗しても旧データが残る。point id は決定的なので再取り込みは上書きになる。

### 外部依存

Qdrant、HTTP 埋め込みサービス(`EMBED_URL`、任意で `EMBED_FALLBACK_URL`)、ローカルの llama-server、Anthropic API(任意・公開ソースのみ)、Jina Reader(`render: true` のソース)、Discord webhook(任意)。

### 主要な制約と理由

- **非公開ソースは Anthropic に送らない**: `design` / `notes` は `local_only=True`。ローカル PDF と、query(署名付き)・userinfo・パス型トークン付きの PDF URL も `--allow-cloud` が無い限りローカルのみ。`arxiv` コマンドのブログ経路も同様に、これらの URL の本文はローカルのみ(#468。`arxiv --allow-cloud` で解除)。パス型トークンの判定は `doc_ingest/core/url_guard.py` の `is_private_url` 1 箇所: 任意の位置の `/s/`・`/share/`・`/shared/` の次に区間がある共有リンク型(`/index.php/s/<token>` も含む)、または英字と数字を両方含む 20 字以上の英数字(`-` `_` 可、`.` なし)の区間。ただし小文字の単語と数字だけを `-` でつないだスラッグ(`introducing-claude-3-5-sonnet`)は除く。ヒューリスティックなので、未知の形のトークンは公開扱いになりうる。`external.yaml` の `render: true` は `is_private_url` が真の URL(query / userinfo / パス型トークン付き)を Jina に送らず失敗として扱う(#491, #507)。
- **要約に失敗した生テキストを埋め込まない**: 失敗したチャンクはスキップ(`DistillError`)。ただし `external` は設計上、公開ドキュメントの生チャンクをそのまま埋め込む。
- **取り込んだ文書は信頼しない**: `<document>` で囲み、中の指示に従わないよう明記する(完全な防御ではない)。`trust` を point に保存し検索で表示する。
- **パス検査**: `doc_ingest/core/path_guard.py` は `design` / `notes` の FILE 引数を `DOC_INGEST_BASE_DIR`(既定は cwd)配下に制限する。`pdf` には適用されない。パイプライン内では symlink やリポ外に解決されるファイルは読まず、その point を削除する(`escapes_repo`)。
- **文書の識別子**: `doc_ingest/core/doc_key.py` が `<repo>/<リポ内パス>` で識別し、別リポの同名ファイルの衝突と、フック(相対)・手動(絶対)の不一致を防ぐ。表示用の `file_path` は `<repo>/<リポ内パス>` のままだが、point id は `make_id("<repo_id>:<rel_path>:<chunk>")`(#410。`repo_id` は初回コミット SHA の先頭 12 桁、`rel_path` はリポ内の相対パス。どちらも payload に保存)。ディレクトリ名を変えても id は変わらず、同名ディレクトリの別リポは別 id になる。`replace_points` は旧 point を (`repo_id`, `rel_path`) の一致、または `repo_id` を持たない移行前の point の `file_path` 一致で探すので、`migrate_repo_id.py` より先に出しても重複しない。要約に失敗したチャンクは新旧どちらの id の point も残す。`repo_id` が無い場合(shallow clone・コミット無し・git 外)は従来の id (`<key>:<chunk>`) で、`file_path` だけで絞る。symlink(リンク切れを含む)は、リンク先ではなく symlink 自身の解決前の key で point を削除する(`lexical_doc_key`)。
- **URL 検査**: `doc_ingest/core/url_guard.py` は https のみ、解決された全アドレスが公開アドレスの場合だけ許可。リダイレクトごとに再検査し、接続時に検証した IP にだけ接続(DNS rebinding 対策)、プロキシ環境変数は無視、本文サイズに上限を設ける。
- **上限と秘匿**: `MAX_CHUNKS_PER_DOC` `MAX_LOCAL_BYTES` `MAX_DOWNLOAD_BYTES` で入力による負荷を制限。例外メッセージ中の URL は `doc_ingest/core/redact.py` で除去。フックは `.env` を `source` せず解析する。
- **終了コード**: `design` / `notes` は失敗ファイルがあれば 1、`sync` は失敗ソースがあれば 1(蒸留スキップのチャンクは警告のみ)。git フックは `|| true` で無視する。
