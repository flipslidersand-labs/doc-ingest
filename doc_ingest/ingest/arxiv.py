"""Ingest arxiv papers and tech blog posts into Qdrant research collection."""

import io
import logging
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from urllib.parse import urlsplit

from doc_ingest.core.distiller import distill_paper, distill_webpage
from doc_ingest.core.html import extract_markdown, looks_like_html
from doc_ingest.core.ids import make_id
from doc_ingest.core.pdf_text import extract_pdf_text
from doc_ingest.core.qdrant import upsert
from doc_ingest.core.redact import redact_urls
from doc_ingest.core.schema import Collection
from doc_ingest.core.url_guard import (
    assert_safe_url,
    is_private_url,
    log_url,
    safe_download,
    safe_get,
    strip_url,
)

_log = logging.getLogger(__name__)

COLLECTION = Collection.RESEARCH.value
_PDF_TEXT_LIMIT = 8000  # 要約に渡す本文の最大文字数
_ATOM_NS = "http://www.w3.org/2005/Atom"
_ARXIV_HOSTS = {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}
_TEXTUAL_APP_TYPES = {
    "application/json",
    "application/xml",
    "application/xhtml+xml",
    "application/markdown",
    "application/x-markdown",
    "application/yaml",
    "application/x-yaml",
}
_ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")


def _is_octet_stream(content_type: str) -> bool:
    return content_type.split(";")[0].strip().lower() == "application/octet-stream"


def _is_textual(content_type: str, content: bytes) -> bool:
    """False for a declared binary Content-Type (pdf, image, zip, ...).

    A missing Content-Type is allowed: the body is then judged on its text alone.
    ``application/octet-stream`` is allowed only when *content* is strictly valid UTF-8
    without NUL bytes and does not start with %PDF- (sites that serve docs or specs with
    a generic type). *content* is required so the check cannot fail open.
    """
    ct = content_type.split(";")[0].strip().lower()
    if not ct or ct.startswith("text/"):
        return True
    if ct == "application/octet-stream":
        if b"\x00" in content or content.startswith(b"%PDF-"):
            return False
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True
    return ct.endswith(("+xml", "+json")) or ct in _TEXTUAL_APP_TYPES


def _arxiv_id(url: str) -> str | None:
    """New-style arXiv id from an abs/pdf URL. The version (``v2``) and ``.pdf`` are dropped.

    The id is matched exactly (``YYMM.NNNNN``) so a trailing ``.`` from ``….pdf`` is not
    swallowed into it (#219) and an over-long digit run is not silently truncated.
    """
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if host not in _ARXIV_HOSTS:
        return None
    m = re.match(r"/(?:abs|pdf)/(\d{4}\.\d{4,5})(?!\d)", parts.path)
    return m.group(1) if m else None


def _validate_arxiv_id(arxiv_id: str) -> str:
    """Validate arxiv_id format before use in URL to prevent injection."""
    if not _ARXIV_ID_RE.fullmatch(arxiv_id):
        raise ValueError(f"不正な arxiv_id フォーマット: {arxiv_id!r}")
    return arxiv_id


def _fetch_arxiv(arxiv_id: str) -> dict:
    _validate_arxiv_id(arxiv_id)
    resp = safe_get(f"https://export.arxiv.org/api/query?id_list={arxiv_id}", timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    entries = root.findall(f"{{{_ATOM_NS}}}entry")
    if not entries:
        raise ValueError(f"{arxiv_id} が見つかりません")
    entry = entries[0]

    def _text(tag: str) -> str:
        el = entry.find(f"{{{_ATOM_NS}}}{tag}")
        return el.text.strip() if el is not None and el.text else ""

    authors = [
        name.text.strip()
        for author in entry.findall(f"{{{_ATOM_NS}}}author")
        for name in author.findall(f"{{{_ATOM_NS}}}name")
        if name.text
    ]
    published_raw = _text("published")
    return {
        "title": _text("title"),
        "abstract": _text("summary"),
        "authors": authors,
        "published_date": published_raw[:10] if published_raw else "",
    }


def _fetch_pdf_text(arxiv_id: str) -> str:
    try:
        buf = io.BytesIO()
        # arxiv.org 宛の固定 URL でも、上限なしの全量読みと未検証のリダイレクトは避ける (#224)
        safe_download(f"https://arxiv.org/pdf/{arxiv_id}", buf, timeout=60)
        # 要約に使うのは先頭だけ。巨大な PDF の全ページは読まない
        return extract_pdf_text(buf.getvalue(), limit=_PDF_TEXT_LIMIT)
    except Exception as e:  # noqa: BLE001
        _log.warning("PDF fetch failed (%s), using abstract only", redact_urls(e))
        return ""


def ingest_arxiv(url: str, tags: list[str] | None = None, allow_cloud: bool = False) -> None:
    """Ingest an arxiv paper or tech blog post.

    A blog URL carrying a query (signed-URL token) or userinfo is private, like in ingest_pdf:
    it is summarised by the local LLM only unless allow_cloud=True (#468).
    """
    tags = tags or []
    now = datetime.now(UTC).isoformat()

    arxiv_id = _arxiv_id(url)
    if arxiv_id:
        meta = _fetch_arxiv(arxiv_id)
        body = _fetch_pdf_text(arxiv_id)
        if not meta["abstract"].strip() and not body.strip():
            raise ValueError(f"{arxiv_id} の抄録も本文も空のため要約しません")
        distilled = distill_paper(meta["abstract"], body=body)
        points = [
            {
                "id": make_id(arxiv_id),
                "text": distilled,
                "source": "arxiv",
                "trust": "external",
                "arxiv_id": arxiv_id,
                "title": meta["title"],
                "authors": meta["authors"],
                "published_date": meta["published_date"],
                "tags": tags,
                "ingested_at": now,
            }
        ]
    else:
        # tech blog — validate before fetching to prevent SSRF; safe_get re-validates every
        # redirect hop (httpx.get does not follow redirects, so a 301 to the canonical URL failed)
        assert_safe_url(url)
        hops: list[str] = []
        resp = safe_get(url, timeout=30, hops=hops)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        if not _is_textual(ctype, resp.content):
            raise ValueError(
                f"本文がテキストではない応答です (Content-Type: {ctype}): {log_url(url)}"
            )
        # octet-stream was judged as UTF-8, so decode it the same way (ignore any charset)
        body = resp.content.decode("utf-8") if _is_octet_stream(ctype) else resp.text
        if not body.strip():
            raise ValueError(f"本文が空の応答です: {log_url(url)}")
        if looks_like_html(resp.headers.get("content-type", ""), body):
            # Summarise the article, not <head>/scripts/CSS (distill_webpage truncates to 5000 chars)
            body = extract_markdown(body)
            if not body:
                raise ValueError(
                    f"本文を抽出できませんでした (HTML から記事本文が見つからない): {log_url(url)}"
                )
        # 署名付き (query) / userinfo 付き URL の本文は Anthropic に送らない。fragment のみなら公開扱い
        # リダイレクト先が署名付き URL なら、入力 URL が素でも同様 (#481)
        secret = is_private_url(url) or any(is_private_url(h) for h in hops)
        local_only = secret and not allow_cloud
        distilled = distill_webpage(body, local_only=local_only)
        uid = make_id(url)
        points = [
            {
                "id": uid,
                "text": distilled,
                "source": "blog",
                "trust": "external",
                "source_url": strip_url(url),
                "tags": tags,
                "ingested_at": now,
            }
        ]

    upsert(COLLECTION, points)
    _log.info("ingested %s → %s", log_url(url), COLLECTION)
