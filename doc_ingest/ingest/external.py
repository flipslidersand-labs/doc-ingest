"""Sync external API docs with ETag-based freshness detection."""

import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from ruamel.yaml import YAML

from doc_ingest.core.chunker import MIN_CHUNK_TOKENS, cap_chunks, chunk_markdown, count_tokens
from doc_ingest.core.config import get_settings
from doc_ingest.core.html import extract_markdown, looks_like_html
from doc_ingest.core.ids import make_id
from doc_ingest.core.qdrant import payload_values, replace_points
from doc_ingest.core.redact import redact_urls
from doc_ingest.core.retry import with_retry
from doc_ingest.core.schema import Collection
from doc_ingest.core.url_guard import (
    ResolveError,
    UnsafeURLError,
    assert_safe_url,
    is_private_url,
    log_url,
    safe_get,
    strip_url,
)

_log = logging.getLogger(__name__)

COLLECTION = Collection.EXTERNAL_DOCS.value
SOURCES_FILE = Path(__file__).parents[2] / "sources" / "external.yaml"
# 実行状態 (ETag・最終 sync・失敗時刻) は設定と分け、追跡対象外のファイルに置く (#291)。
STATE_FILE = Path(__file__).parents[2] / "sources" / "external.state.yaml"
STATE_KEYS = ("last_etag", "last_synced", "failed_at")
MAX_RETRIES = 3
# 生チャンクをそのまま埋め込むので、e5 の 512 token 上限 (超過は黙って切り詰め) に収める。
# チャンカーの既定 400 は tiktoken 基準で、e5 のトークナイザではコードの多い文章が最大 1.41 倍になり
# 13/412 チャンクが 512 を超えた (#211)。300 なら e5 の最大 422 で、文脈を ~50 tokens 前置しても収まる。
EXTERNAL_MAX_SECTION_TOKENS = 300
JINA_BASE = "https://r.jina.ai/"
_yaml = YAML()
_yaml.preserve_quotes = True


def _load_state() -> dict:
    """state を読む。壊れていても sync は止めず、空扱いにして設定の値を種に使う (最悪でも全件取り直し)。"""
    if not STATE_FILE.exists():
        return {}
    try:
        state = _yaml.load(STATE_FILE.read_text()) or {}
    except Exception as e:  # noqa: BLE001 - 構文エラー等どんな破損でも sync を止めない
        _log.warning("state file unreadable (%s): %s — ignoring", STATE_FILE.name, type(e).__name__)
        return {}
    if not isinstance(state, dict):
        _log.warning("state file malformed (not a mapping) — ignoring")
        return {}
    return {u: st for u, st in state.items() if isinstance(st, dict)}


def _load_sources():
    """設定 (external.yaml) に実行状態 (STATE_FILE) を重ねて返す。

    state に載っている URL は設定側の旧い状態キーを捨てて state を使う (消えた failed_at を復活させない)。
    state に無い URL は設定側の値を種として使う (移行用)。
    """
    sources = _yaml.load(SOURCES_FILE.read_text()) or []
    urls = [src["url"] for src in sources]

    def duplicates(items: list[str]) -> list[str]:
        return sorted({u for u in items if items.count(u) > 1})

    # state は URL がキーなので、重複すると状態が黙って共有される
    if dups := duplicates(urls):
        raise ValueError(f"duplicate url in {SOURCES_FILE.name}: {[strip_url(u) for u in dups]}")
    # source_url は query/fragment を落として保存し、replace_points はそれで絞り込む。query だけ違う
    # 2 ソースは同じ値になり、一方の sync が他方の point を stale として消すので設定で弾く (#359)
    if clash := duplicates([strip_url(u) for u in urls]):
        raise ValueError(
            f"duplicate url in {SOURCES_FILE.name} (same after dropping query/fragment): {clash}"
        )
    state = _load_state()
    for src in sources:
        st = state.get(src["url"])
        if st is None:
            continue
        for k in STATE_KEYS:
            src.pop(k, None)
        src.update(st)
    return sources


def _save_sources(sources) -> None:
    """実行状態だけを STATE_FILE に書く。設定ファイルは書き換えない。"""
    state = {s["url"]: {k: s[k] for k in STATE_KEYS if k in s} for s in sources}
    with tempfile.NamedTemporaryFile("w", dir=STATE_FILE.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
        try:
            _yaml.dump(state, f)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)  # 失敗時に .tmp を残さない
            raise
    tmp.replace(STATE_FILE)  # POSIX atomic rename


class _ServerError(Exception):
    """5xx response — retried like a network error."""


def _fetch_with_retry(url: str, headers: dict) -> httpx.Response | None:
    shown = log_url(url)  # ログには query/fragment・パス型トークンを出さない (#359, #515)

    def attempt() -> httpx.Response:
        resp = safe_get(url, headers=headers, timeout=30)
        if resp.status_code >= 500:
            raise _ServerError(f"HTTP {resp.status_code}")
        return resp

    def log_retry(n: int, e: Exception) -> None:
        _log.debug("retry %d/%d %s → %s", n + 1, MAX_RETRIES, shown, redact_urls(e))

    try:
        return with_retry(
            attempt,
            retries=MAX_RETRIES,
            is_retryable=lambda e: isinstance(e, (_ServerError, httpx.RequestError)),
            on_retry=log_retry,
        )
    except UnsafeURLError as e:
        _log.warning("blocked %s: %s", shown, redact_urls(e))
    except ResolveError as e:  # httpx.RequestError の子なので先に拾う (#420)
        _log.warning("resolve failed %s: %s", shown, redact_urls(e))
    except (_ServerError, httpx.RequestError):
        pass  # gave up — the caller logs the failure
    return None


@dataclass
class FetchResult:
    """Phase 1 (取得) の結果。Phase 2 (反映) はこれだけを見る。"""

    status: Literal["ready", "skipped", "failed"]
    url: str
    source: dict
    new_etag: str = ""
    points: list[dict] = field(default_factory=list)
    not_modified: bool = False  # 304: 前回の取得が成功した状態から変わっていない

    @classmethod
    def skipped(cls, url: str, source: dict, not_modified: bool = False) -> "FetchResult":
        return cls("skipped", url, source, not_modified=not_modified)

    @classmethod
    def failed(cls, url: str, source: dict) -> "FetchResult":
        return cls("failed", url, source)

    @classmethod
    def ready(cls, url: str, source: dict, new_etag: str, points: list[dict]) -> "FetchResult":
        return cls("ready", url, source, new_etag, points)


def _fetch_source(source: dict, force: bool, now: str) -> FetchResult:
    """Fetch + extract content for one source. Thread-safe: reads source, never writes it."""
    url = source["url"]
    # 識別 (point id・状態のキー) は元の URL のまま。ログ・source_url・通知に出すのは query/fragment を
    # 落とした形 (署名・トークンが検索結果やログに残らないように) (#359)
    stored = strip_url(url)  # source_url に保存する値 (パスは残す)
    shown = log_url(url)  # ログ用。パス型トークンは伏せる (#515)
    try:
        # 名前解決の失敗 (ResolveError) は一時的かもしれないのでリトライする。安全上の拒否は即失敗 (#420)
        with_retry(
            lambda: assert_safe_url(url),
            retries=MAX_RETRIES,
            is_retryable=lambda e: isinstance(e, ResolveError),
            on_retry=lambda n, e: _log.debug(
                "retry %d/%d %s → %s", n + 1, MAX_RETRIES, shown, redact_urls(e)
            ),
        )
    except UnsafeURLError as exc:
        _log.warning("blocked unsafe URL: %s", redact_urls(exc))
        return FetchResult.failed(url, source)
    except ResolveError as exc:
        _log.warning("resolve failed %s: %s", shown, redact_urls(exc))
        return FetchResult.failed(url, source)
    stored_etag = source.get("last_etag", "")
    headers: dict[str, str] = {}
    if stored_etag and not force:
        headers["If-None-Match"] = stored_etag

    use_jina = source.get("render", False)
    if use_jina and is_private_url(url):
        # query/userinfo/パス型トークン付きの URL は第三者 (Jina) に送らない。strip した URL は別ページを取りうるので代用もしない
        _log.warning(
            "render: true is not allowed for a URL with query/userinfo/path token: %s", shown
        )
        return FetchResult.failed(url, source)
    fetch_url = JINA_BASE + url if use_jina else url

    resp = _fetch_with_retry(fetch_url, headers)
    if resp is None:
        _log.warning("failed %s (gave up after %d attempts)", shown, MAX_RETRIES)
        return FetchResult.failed(url, source)

    if resp.status_code == 304:
        _log.info("up-to-date %s", shown)
        return FetchResult.skipped(url, source, not_modified=True)

    if not resp.is_success:
        _log.warning("failed %s → HTTP %d (continuing)", shown, resp.status_code)
        return FetchResult.failed(url, source)

    new_etag = resp.headers.get("etag", "")
    body = resp.text

    if use_jina:
        if not body.strip():
            _log.warning("Jina returned empty body, skipping: %s", shown)
            return FetchResult.skipped(url, source)
    elif looks_like_html(resp.headers.get("content-type", ""), body):
        extracted = extract_markdown(body)
        if extracted:
            body = extracted
        else:
            _log.warning("HTML extraction empty, skipping (raw HTML not ingested): %s", shown)
            return FetchResult.skipped(url, source)

    if count_tokens(body.strip()) < MIN_CHUNK_TOKENS:
        # 本文全体が短い 200(エラーページ等)は chunk_markdown に渡さず skip する (#297)。
        # chunk_markdown は短い節を結合して残すので、保護はここで明示的に持つ (#452)
        _log.warning("no chunks extracted, skipping (existing points and ETag kept): %s", shown)
        return FetchResult.skipped(url, source)
    chunks = cap_chunks(chunk_markdown(body, max_section_tokens=EXTERNAL_MAX_SECTION_TOKENS), shown)
    points = [
        {
            "id": make_id(f"{url}:{c['chunk_index']}"),
            "text": c["text"],
            "source": "external-api",
            "trust": "external",
            "source_url": stored,
            "section": c["section"],
            "doc_type": source.get("type", "external-api"),
            "tags": source.get("tags", []),
            "ingested_at": now,
        }
        for c in chunks
    ]
    if not points:
        # 短い 200(エラーページ等)で既存 point を全削除し ETag を固定しない (#297)
        _log.warning("no chunks extracted, skipping (existing points and ETag kept): %s", shown)
        return FetchResult.skipped(url, source)
    return FetchResult.ready(url, source, new_etag, points)


def _notify_discord(
    synced: int,
    total_chunks: int,
    skipped: list[str],
    failed: list[str],
    ts: str,
) -> None:
    webhook_url = get_settings().discord_webhook_url
    if not webhook_url:
        return
    status = "✅" if not failed else "⚠️"
    lines = [
        f"{status} doc-ingest sync 完了 ({ts})",
        f"synced: {synced} sources / {total_chunks} chunks",
        f"skipped: {len(skipped)}"
        + (f" ({', '.join(skipped[:3])}{'…' if len(skipped) > 3 else ''})" if skipped else ""),
        f"failed: {len(failed)}"
        + (f" ({', '.join(failed[:3])}{'…' if len(failed) > 3 else ''})" if failed else ""),
    ]
    try:
        resp = httpx.post(webhook_url, json={"content": "\n".join(lines)}, timeout=10)
        resp.raise_for_status()
    except Exception as e:  # noqa: BLE001
        # webhook の URL はそれ自体が認証情報。httpx の例外メッセージは URL を含むので伏せる
        _log.warning("Discord notify failed: %s", redact_urls(e))


@dataclass
class _Summary:
    """Phase 2 の集計。通知とソース保存の要否に使う。"""

    synced: int = 0
    total_chunks: int = 0
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    changed: bool = False


def _apply_result(result: FetchResult, now: str, dry_run: bool, summary: _Summary) -> None:
    """ソース1件の結果を Qdrant とソースのメタデータ (source dict) に反映し、summary に積む。"""
    source = result.source
    url = strip_url(result.url)  # 通知・source_url の絞り込みに使う表示用 (#359)
    shown = log_url(result.url)  # ログ用。パス型トークンは伏せる (#515)

    if result.status == "failed":
        source["failed_at"] = now
        summary.changed = True
        summary.failed.append(url)
        return

    if result.status == "skipped":
        summary.skipped.append(url)
        if result.not_modified and not dry_run and "failed_at" in source:
            # 304 = 保存済みの内容が最新。過去の一時失敗の記録を残さない
            source.pop("failed_at")
            summary.changed = True
        return

    # status == "ready"
    points = result.points
    if dry_run:
        _log.info("dry-run %s → %d chunks (not written)", shown, len(points))
        return

    try:
        replace_points(COLLECTION, "source_url", url, points)
    except Exception as e:  # noqa: BLE001 - isolate one source's failure from the rest
        _log.warning("failed %s → %s: %s (continuing)", shown, type(e).__name__, redact_urls(e))
        source["failed_at"] = now
        summary.changed = True
        summary.failed.append(url)
        return

    if result.new_etag:
        source["last_etag"] = result.new_etag
    source["last_synced"] = now
    source.pop("failed_at", None)
    summary.changed = True
    summary.synced += 1
    summary.total_chunks += len(points)
    _log.info("synced %s (%d chunks) → %s", shown, len(points), COLLECTION)


def _finish_sync(sources: list, summary: _Summary) -> None:
    """ソースの書き戻しと、全体のサマリ通知。"""
    if summary.changed:
        _save_sources(sources)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    _notify_discord(summary.synced, summary.total_chunks, summary.skipped, summary.failed, ts)


def _prune_removed(sources: list, dry_run: bool, summary: _Summary) -> None:
    """設定に無い source_url の point を消す (--prune 時のみ, #492)。

    比べるキーは保存側と同じ strip_url 後の値。消した URL の実行状態は、設定にある URL だけを
    書く _save_sources で捨てる。
    """
    keep = {strip_url(s["url"]) for s in sources}
    try:
        # 他ツールが同じ collection に書いた point は消さない (source で絞る, #508)
        stored = payload_values(COLLECTION, "source_url", must={"source": "external-api"})
    except Exception as e:  # noqa: BLE001 - 一覧の失敗で _finish_sync (保存・通知) を飛ばさない
        _log.warning("prune list failed → %s: %s", type(e).__name__, redact_urls(e))
        summary.failed.append("prune")
        return
    stale = sorted(stored - keep)
    for stored_url in stale:
        url = strip_url(stored_url)  # 表示用。#359 以前の query 付きの値をログに出さない
        shown = log_url(stored_url)  # ログ用。パス型トークンは伏せる (#515)
        if dry_run:
            _log.info("dry-run prune %s (not deleted)", shown)
            continue
        try:
            replace_points(COLLECTION, "source_url", stored_url, [])  # 削除は保存値で一致させる
        except Exception as e:  # noqa: BLE001 - 1 件の失敗で残りの prune を止めない
            _log.warning("prune failed %s → %s: %s", shown, type(e).__name__, redact_urls(e))
            summary.failed.append(url)
            continue
        _log.info("pruned %s from %s", shown, COLLECTION)
    if stale and not dry_run:
        summary.changed = True  # 外した URL の state を書き戻しで捨てる


def sync_external(force: bool = False, dry_run: bool = False, prune: bool = False) -> int:
    """Returns the number of failed sources (fetch / write failures and exceptions). A source
    skipped because it is unchanged (ETag match) is not a failure; the CLI exits 1 on any (#350).

    With *prune*, points of source_urls no longer in external.yaml are deleted (#492)."""
    sources = _load_sources()
    now = datetime.now(UTC).isoformat()

    # Phase 1: parallel fetch + content extraction (I/O bound)
    fetch_results: list[FetchResult | None] = [None] * len(sources)
    with ThreadPoolExecutor(max_workers=get_settings().sync_workers) as pool:
        future_to_idx = {
            pool.submit(_fetch_source, source, force, now): i for i, source in enumerate(sources)
        }
        for fut in as_completed(future_to_idx):
            i = future_to_idx[fut]
            try:
                fetch_results[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                url = sources[i]["url"]
                _log.warning(
                    "failed %s → %s: %s (continuing)",
                    log_url(url),
                    type(e).__name__,
                    redact_urls(e),
                )
                fetch_results[i] = FetchResult.failed(url, sources[i])

    # Phase 2: sequential upsert + metadata update (preserves source order)
    summary = _Summary()
    for result in fetch_results:
        if result is not None:
            _apply_result(result, now, dry_run, summary)

    if prune:
        _prune_removed(sources, dry_run, summary)

    if not dry_run:
        _finish_sync(sources, summary)
    return len(summary.failed)
