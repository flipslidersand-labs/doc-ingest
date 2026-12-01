"""Markdown section-level chunker and plain text chunker."""

import logging
import re

import tiktoken

from core.config import get_settings

_log = logging.getLogger(__name__)

# multilingual-e5-base context window: 512 tokens. Leave headroom for the
# "query: " / "passage: " prefix that the embedding service prepends.
MAX_SECTION_TOKENS = 400
MIN_CHUNK_TOKENS = 10  # これ未満のチャンクは単独にしない(先頭は結合、末尾は直前に結合か残す)

_MIN_CHUNK_TOKENS = MIN_CHUNK_TOKENS

_enc = tiktoken.get_encoding("cl100k_base")


def cap_chunks(chunks: list[dict], label: str) -> list[dict]:
    """Keep at most ``MAX_CHUNKS_PER_DOC`` chunks (the first ones); warn when truncating."""
    limit = get_settings().max_chunks_per_doc
    if len(chunks) <= limit:
        return chunks
    _log.warning(
        "%s: %d chunks exceeds MAX_CHUNKS_PER_DOC=%d, keeping the first %d",
        label,
        len(chunks),
        limit,
        limit,
    )
    return chunks[:limit]


def _count_tokens(text: str) -> int:
    return len(_encode(text))


def count_tokens(text: str) -> int:
    return _count_tokens(text)


def _encode(text: str) -> list[int]:
    # 本文中の <|endoftext|> 等は特殊トークンではなく通常の文字列として数える (#395)
    return _enc.encode(text, disallowed_special=())


def _has_content(text: str) -> bool:
    """False for text with no letter/digit/CJK character (whitespace and punctuation only)."""
    return any(ch.isalnum() for ch in text)


def _hard_split_tokens(text: str, max_tokens: int) -> list[str]:
    """Split a single oversized text into pieces of at most *max_tokens* tokens.

    A token can end in the middle of a multi-byte character (Japanese, emoji, ...). Decoding
    fixed-size token slices turned those into U+FFFD and lost characters (#220), so the cut is
    moved back to the nearest token boundary that is also a valid UTF-8 boundary. Joining the
    pieces gives back exactly *text*.
    """
    token_bytes = _enc.decode_tokens_bytes(_encode(text))
    n = len(token_bytes)
    pieces: list[str] = []
    start = 0
    while start < n:
        end = min(start + max(max_tokens, 1), n)
        piece = None
        # 1) shrink to the nearest cut that is a whole-character boundary (at most a few tokens)
        for e in range(end, start, -1):
            try:
                piece, end = b"".join(token_bytes[start:e]).decode("utf-8"), e
                break
            except UnicodeDecodeError:
                continue
        # 2) if not even one whole character fits in max_tokens, take the smallest whole
        #    character instead of looping (the remainder is valid UTF-8, so this terminates)
        if piece is None:
            for e in range(end + 1, n + 1):
                try:
                    piece, end = b"".join(token_bytes[start:e]).decode("utf-8"), e
                    break
                except UnicodeDecodeError:
                    continue
        pieces.append(piece)
        start = end
    return pieces


def _split_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Group paragraphs into pieces each <= max_tokens.

    A single paragraph longer than max_tokens is hard-split via the tokenizer
    so every output piece is guaranteed to fit.
    """
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    sep = _count_tokens("\n\n")  # 結合の区切りも token に数える (chunk_text と同じ。#366)
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for para in paragraphs:
        para_tokens = _count_tokens(para)
        # Hard-split a paragraph that alone exceeds the limit.
        if para_tokens > max_tokens:
            if current:
                pieces.append("\n\n".join(current))
                current, size = [], 0
            pieces.extend(_hard_split_tokens(para, max_tokens))
            continue
        if current and size + sep + para_tokens > max_tokens:
            pieces.append("\n\n".join(current))
            current, size = [], 0
        size += para_tokens + (sep if current else 0)
        current.append(para)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_text(text: str, chunk_tokens: int = 200) -> list[dict]:
    """Split plain text into chunks bounded by token count."""
    paragraphs = []
    for p in re.split(r"\n{2,}", text):
        p = p.strip()
        if not p:
            continue
        # 区切りの無い長い段落 (PDF の 1 ページ = 1 段落など) は上限で分割する。
        # しないと e5 の 512 token を超え、埋め込みで末尾が黙って切れる (#296)
        if _count_tokens(p) > MAX_SECTION_TOKENS:
            paragraphs.extend(_split_by_tokens(p, MAX_SECTION_TOKENS))
        else:
            paragraphs.append(p)
    chunks, current, size, idx = [], [], 0, 0
    sep = _count_tokens("\n\n")  # 結合の区切りも token に数える (段落の合計だけだと超える)
    for para in paragraphs:
        t = _count_tokens(para)
        # 足してから判定すると 199 + 400 = 599 token のチャンクができ、e5 の 512 を超える。
        # 足す前に上限を見て、超えるなら今のチャンクを確定する (#351)。
        # ただし極短い段落(見出し・末尾の一行)は単独チャンクにせず前後に結合する:
        # 単独だと 10 token 未満で捨てられる(末尾)か、ノイズの点になる(先頭)。
        # 結合しても超過は 10 token 未満で、512 に対する余裕(上限 400)に収まる。
        total = size + sep + t
        tiny = size < _MIN_CHUNK_TOKENS or t < _MIN_CHUNK_TOKENS
        if (
            current
            and total > MAX_SECTION_TOKENS
            and not (tiny and total <= MAX_SECTION_TOKENS + _MIN_CHUNK_TOKENS)
        ):
            chunks.append({"text": "\n\n".join(current), "section": "", "chunk_index": idx})
            idx += 1
            current, size = [], 0
        size += t + (sep if current else 0)
        current.append(para)
        if size >= chunk_tokens:
            body = "\n\n".join(current)
            chunks.append({"text": body, "section": "", "chunk_index": idx})
            idx += 1
            current, size = [], 0
    if current:
        body = "\n\n".join(current)
        if _count_tokens(body) >= _MIN_CHUNK_TOKENS:
            chunks.append({"text": body, "section": "", "chunk_index": idx})
        elif chunks and _has_content(body):
            # 末尾の短い段落(「以上」・署名など)を捨てない (#366)。直前のチャンクに収まるなら
            # 結合し、収まらないなら独立チャンクとして残す。文書が短い段落だけのときは従来どおり捨てる。
            merged = chunks[-1]["text"] + "\n\n" + body
            if _count_tokens(merged) <= MAX_SECTION_TOKENS:
                chunks[-1]["text"] = merged
            else:
                chunks.append({"text": body, "section": "", "chunk_index": idx})
    return chunks


_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _split_sections(text: str) -> list[str]:
    """Split on line-start ``## `` / ``### `` outside fenced code blocks (#397).

    A fence closes with the same character, at least as long as the opener, and nothing but
    whitespace after it (CommonMark). An unclosed fence runs to the end of the text.
    """
    sections: list[str] = []
    current: list[str] = []
    fence = ""  # 開いているフェンスの文字列 (空なら外)
    for line in text.split("\n"):
        m = _FENCE_RE.match(line)
        if fence:
            closes = m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence)
            if closes and not m.group(2).strip():
                fence = ""
        elif m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = m.group(1)
        elif re.match(r"#{2,3} ", line):
            sections.append("\n".join(current))
            current = [line.split(" ", 1)[1]]
            continue
        current.append(line)
    sections.append("\n".join(current))
    return sections


def chunk_markdown(text: str, max_section_tokens: int = MAX_SECTION_TOKENS) -> list[dict]:
    """Chunk by ``##`` / ``###`` sections; pieces under 10 tokens are merged, not dropped (#452).

    A short piece (heading included, or the short tail of a split section) is appended to the
    previous chunk when the result fits *max_section_tokens*; a short piece before any chunk is
    put in front of the next one. When merging would exceed the limit it stays a chunk of its
    own. Only pieces without any letter/digit (``_has_content`` false) are dropped.
    Merging shifts ``chunk_index`` (and so point IDs); ingestion replaces the points anyway.
    """
    chunks: list[dict] = []
    lead: list[str] = []  # 先頭の短い節 (まだ直前のチャンクが無い)
    lead_heading = ""

    def flush_lead() -> None:
        nonlocal lead, lead_heading
        if lead:
            chunks.append(
                {"text": "\n\n".join(lead), "section": lead_heading, "chunk_index": len(chunks)}
            )
            lead = []

    for section in _split_sections(text):
        body = section.strip()
        heading = body.split("\n", 1)[0].strip()
        pieces = (
            [body]
            if _count_tokens(body) <= max_section_tokens
            else _split_by_tokens(body, max_section_tokens)
        )
        for piece in pieces:
            if _count_tokens(piece) < _MIN_CHUNK_TOKENS:
                if not _has_content(piece):
                    continue
                if chunks and not lead:
                    merged = chunks[-1]["text"] + "\n\n" + piece
                    if _count_tokens(merged) <= max_section_tokens:
                        chunks[-1]["text"] = merged
                        continue
                    chunks.append({"text": piece, "section": heading, "chunk_index": len(chunks)})
                    continue
                if lead and _count_tokens("\n\n".join([*lead, piece])) > max_section_tokens:
                    flush_lead()
                if not lead:
                    lead_heading = heading
                lead.append(piece)
                continue
            if lead:
                merged = "\n\n".join([*lead, piece])
                if _count_tokens(merged) <= max_section_tokens:
                    chunks.append(
                        {"text": merged, "section": lead_heading, "chunk_index": len(chunks)}
                    )
                    lead = []
                    continue
                flush_lead()
            chunks.append({"text": piece, "section": heading, "chunk_index": len(chunks)})
    flush_lead()
    return chunks
