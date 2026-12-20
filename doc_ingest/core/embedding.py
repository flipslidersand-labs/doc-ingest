"""Embedding acquisition: HTTP embedding service (with fallback + retry).

Split out of doc_ingest/core/qdrant.py (#155): everything about *getting vectors* lives here;
doc_ingest/core/qdrant.py is the thin vector-DB client that calls embed().
"""

import logging
from typing import Literal, get_args

from doc_ingest.core.config import get_settings
from doc_ingest.core.retry import with_retry
from doc_ingest.core.url_guard import describe_http_error, strip_url

_log = logging.getLogger(__name__)

EMBED_RETRIES = 3

VECTOR_SIZE = 768  # multilingual-e5-base (doc_ingest/core/qdrant.py のコレクション次元もこれ)

# e5 は文書に "passage: "、検索クエリに "query: " を付けて学習されている。HTTP embedding-svc は
# mode="index" / "search" でこれを付け替えてから推論する。
# 文書側 (upsert) は "index"、検索クエリ (search) は "search" (#222: 従来はクエリも "index" だった)。
Mode = Literal["index", "search"]
_PURPOSES = frozenset(get_args(Mode))  # prefix は サーバー側で付くので値は持たない


class EmbeddingError(RuntimeError):
    """埋め込みの応答が不正 (ベクトル数が入力と合わない等)。"""


def _post_embed(url: str, texts: list[str], mode: Mode = "index") -> list[list[float]]:
    """POST to *url* and return vectors. Raises on network error or non-2xx."""
    import httpx

    cfg = get_settings()
    resp = httpx.post(
        url,
        json={"texts": texts, "collection": cfg.embed_collection, "mode": mode},
        headers={"X-API-Key": cfg.embed_api_key} if cfg.embed_api_key else {},
        timeout=cfg.embed_timeout,
    )
    resp.raise_for_status()
    return _parse_vectors(resp, url, len(texts))


def _parse_vectors(resp, url: str, expected: int) -> list[list[float]]:
    """200 応答の中身を検証する。違反は EmbeddingError (次の URL を試す対象、リトライはしない)。"""
    where = strip_url(url)

    def bad(why: str) -> EmbeddingError:
        return EmbeddingError(f"embedding response from {where} is invalid: {why}")

    try:
        body = resp.json()
    except ValueError as e:  # JSONDecodeError / UnicodeDecodeError
        raise bad("body is not JSON") from e
    if not isinstance(body, dict) or "vectors" not in body:
        raise bad('no "vectors" key')
    vectors = body["vectors"]
    if not isinstance(vectors, list):
        raise bad(f'"vectors" is {type(vectors).__name__}, not a list')
    if len(vectors) != expected:
        raise bad(f"{len(vectors)} vectors for {expected} texts")
    for v in vectors:
        if not isinstance(v, list) or len(v) != VECTOR_SIZE:
            got = len(v) if isinstance(v, list) else type(v).__name__
            raise bad(f"vector dimension {got}, expected {VECTOR_SIZE}")
    return vectors


def _embed_retryable(e: Exception) -> bool:
    import httpx

    if isinstance(e, httpx.HTTPStatusError):
        # 501 = collection not served by this backend → no retry, move to the next url.
        # Other 4xx (401/403/404/422 ...) are permanent; only 5xx, 408 and 429 are retried (#454).
        code = e.response.status_code
        return (code >= 500 and code != 501) or code in (408, 429)
    return isinstance(e, httpx.TransportError)


def _embed_batch(texts: list[str], mode: Mode = "index") -> list[list[float]]:
    from functools import partial

    import httpx

    cfg = get_settings()

    urls = [u for u in [cfg.embed_url, cfg.embed_fallback_url] if u]
    last_exc: Exception = EmbeddingError("no EMBED_URL configured (set EMBED_URL)")
    for url in urls:

        def _log_retry(attempt: int, e: Exception, url: str = url) -> None:
            _log.warning(
                "embed retry %d/%d — %d texts → %s (url=%s)",
                attempt + 1,
                EMBED_RETRIES,
                len(texts),
                type(e).__name__,
                strip_url(url),
            )

        try:
            vectors = with_retry(
                partial(_post_embed, url, texts, mode),
                retries=EMBED_RETRIES,
                is_retryable=_embed_retryable,
                on_retry=_log_retry,
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 501:
                _log.info("embed: primary returned 501, switching to fallback")
            last_exc = e
        except EmbeddingError as e:  # 200 だが中身が壊れている: リトライせず次の URL へ
            _log.warning("embed: %s", e)
            last_exc = e
        except httpx.TransportError as e:  # timeout / connect / read / protocol / proxy ...
            _log.warning(
                "embed: %s unreachable (%s), trying fallback", strip_url(url), type(e).__name__
            )
            last_exc = e
        else:
            if url != cfg.embed_url:
                _log.warning("embed: using fallback %s (primary unavailable)", strip_url(url))
            return vectors
    if isinstance(last_exc, httpx.HTTPStatusError):
        # str(last_exc) は query・userinfo 付きの URL を含む。連鎖も切る (#431)
        raise EmbeddingError(f"embedding failed: {describe_http_error(last_exc)}") from None
    raise last_exc


def embed(texts: list[str], mode: Mode = "index") -> list[list[float]]:
    """Embed texts in bounded sub-batches so a single POST stays within timeout.

    *mode* is ``"index"`` for documents (e5 ``passage:``) and ``"search"`` for queries (``query:``).
    """
    if mode not in _PURPOSES:
        raise ValueError(f"mode must be one of {sorted(_PURPOSES)}, got {mode!r}")
    cfg = get_settings()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), cfg.embed_batch):
        batch = texts[i : i + cfg.embed_batch]
        got = _embed_batch(batch, mode)
        if len(got) != len(batch):
            # 少なく返ると、呼び出し側の zip が後ろの文書を黙って落とす (ペイロードの欠損)
            raise EmbeddingError(f"embedding returned {len(got)} vectors for {len(batch)} texts")
        vectors.extend(got)
    return vectors
