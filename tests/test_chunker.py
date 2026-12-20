"""Tests for doc_ingest/core/chunker.py"""

from typing import ClassVar

import pytest
import tiktoken

from doc_ingest.core.chunker import (
    MAX_SECTION_TOKENS,
    _split_by_tokens,
    chunk_markdown,
    chunk_text,
    count_tokens,
)
from tests.conftest import override_settings

_enc = tiktoken.get_encoding("cl100k_base")


def _tokens(text: str) -> int:
    return len(_enc.encode(text))


class TestChunkMarkdown:
    def test_splits_on_h2(self):
        md = "## Section A\n" + "x " * 30 + "\n\n## Section B\n" + "y " * 30
        chunks = chunk_markdown(md)
        assert len(chunks) == 2
        assert chunks[0]["section"] == "Section A"
        assert chunks[1]["section"] == "Section B"

    def test_splits_on_h3(self):
        md = "### Deep\n" + "z " * 30
        chunks = chunk_markdown(md)
        assert len(chunks) == 1
        assert chunks[0]["section"] == "Deep"

    def test_short_leading_section_is_merged_into_next(self):
        # #452: 先頭の短い節は捨てず、次のチャンクの前に結合する
        md = "## Tiny\nhi\n\n## Real\n" + "a " * 30
        chunks = chunk_markdown(md)
        assert len(chunks) == 1
        assert chunks[0]["section"] == "Real"  # #476: 本文の主な節の見出し
        assert chunks[0]["text"].startswith("Tiny\nhi") and "Real" in chunks[0]["text"]

    def test_single_line_heading_no_slice_bug(self):
        # regression: heading_end=-1 caused body[:-1] before fix
        md = "## " + "a " * 30
        chunks = chunk_markdown(md)
        assert len(chunks) == 1

    def test_chunk_dict_has_exactly_the_documented_keys(self):
        """#227: 誰も読まない source_url を持たせない。呼び出し側が持つ出所は自分で付ける。"""
        chunks = chunk_markdown("## S\n" + "b " * 30)
        assert set(chunks[0]) == {"text", "section", "chunk_index"}

    def test_empty_text_returns_empty(self):
        assert chunk_markdown("") == []

    def test_hash_lines_inside_code_fence_are_not_headings(self):
        """#397: フェンス内の `## ` で節を分割しない。"""
        md = (
            "## Setup\n```bash\n## install deps first\npip install foo bar baz\n```\n\n"
            "## Next\n" + "n " * 30
        )
        chunks = chunk_markdown(md)
        assert [c["section"] for c in chunks] == ["Setup", "Next"]
        assert chunks[0]["text"].count("```") == 2
        assert "## install deps first" in chunks[0]["text"]

    def test_tilde_fence_and_longer_closing_fence(self):
        md = "## A\n~~~\n## fake\n" + "x " * 30 + "\n~~~~\n## B\n" + "y " * 30
        chunks = chunk_markdown(md)
        assert [c["section"] for c in chunks] == ["A", "B"]

    def test_shorter_or_different_fence_does_not_close(self):
        md = "## A\n````\n```\n## fake\n~~~\n" + "x " * 30 + "\n````\n## B\n" + "y " * 30
        chunks = chunk_markdown(md)
        assert [c["section"] for c in chunks] == ["A", "B"]

    def test_unclosed_fence_runs_to_end(self):
        md = "## A\n" + "x " * 30 + "\n```\n## not a heading\n" + "y " * 30
        chunks = chunk_markdown(md)
        assert [c["section"] for c in chunks] == ["A"]
        assert "## not a heading" in chunks[0]["text"]

    def test_oversized_section_is_subsplit(self):
        # one section whose body far exceeds the cap → multiple chunks
        body = "## Big\n" + "\n\n".join(["word " * 60] * 10)
        chunks = chunk_markdown(body, max_section_tokens=100)
        assert len(chunks) > 1
        assert all(_tokens(c["text"]) <= 100 for c in chunks)
        assert all(c["section"] == "Big" for c in chunks)

    def test_subsplit_chunk_indices_unique(self):
        body = "## Big\n" + "\n\n".join(["word " * 60] * 10)
        indices = [c["chunk_index"] for c in chunk_markdown(body, max_section_tokens=100)]
        assert indices == list(range(len(indices)))

    def test_single_giant_paragraph_hard_split(self):
        # a single paragraph with no blank lines still gets bounded
        chunks = chunk_markdown("## H\n" + "word " * 300, max_section_tokens=100)
        assert all(_tokens(c["text"]) <= 100 for c in chunks)

    def test_small_section_not_split(self):
        chunks = chunk_markdown("## S\n" + "word " * 30, max_section_tokens=400)
        assert len(chunks) == 1

    def test_normal_paragraph_flushed_before_oversized_paragraph(self):
        # A normal-sized paragraph followed by one that alone exceeds
        # max_tokens must flush the pending buffer as its own piece
        # *before* hard-splitting the oversized one (doc_ingest/core/chunker.py:38-40).
        small_para = "word " * 10
        giant_para = "word " * 300
        body = "## H\n" + small_para + "\n\n" + giant_para
        chunks = chunk_markdown(body, max_section_tokens=100)

        assert all(_tokens(c["text"]) <= 100 for c in chunks)
        # The small paragraph must survive as its own flushed piece (with the
        # section heading prefix chunk_markdown adds to a section's first
        # piece), not get merged into / lost by the giant paragraph's
        # hard-split — i.e. exactly one piece has word-count == 10.
        word_counts = [c["text"].count("word") for c in chunks]
        assert word_counts.count(10) == 1
        # No content is dropped: every word from both paragraphs reappears.
        assert sum(word_counts) == 10 + 300


class TestChunkText:
    def test_splits_by_paragraph(self):
        para = "word " * 20  # ~20 tokens
        text = "\n\n".join([para] * 6)
        chunks = chunk_text(text, chunk_tokens=30)
        assert len(chunks) >= 2

    def test_skips_short_remainder(self):
        # single very short paragraph — under 10-token threshold
        chunks = chunk_text("hi", chunk_tokens=100)
        assert chunks == []

    def test_chunk_index_increments(self):
        text = "\n\n".join(["word " * 20] * 5)
        chunks = chunk_text(text, chunk_tokens=30)
        indices = [c["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_chunk_dict_has_exactly_the_documented_keys(self):
        text = "\n\n".join(["word " * 20] * 3)
        chunks = chunk_text(text)
        assert chunks and all(set(c) == {"text", "section", "chunk_index"} for c in chunks)


class TestHardSplitKeepsWholeCharacters:
    """#220: トークン境界で切って decode すると、マルチバイト文字の途中で切れて U+FFFD になった。"""

    SAMPLES: ClassVar[dict[str, str]] = {
        "japanese": "これは日本語のテストです。" * 30,
        "emoji_zwj": "👨‍👩‍👧‍👦🎉🚀🙂" * 40,
        "mixed": "Hello 世界 😀 テスト " * 25,
        "rare_kanji": "𠮷野家の𩸽" * 30,
        "ascii": "word " * 200,
    }

    @pytest.mark.parametrize("name", list(SAMPLES))
    @pytest.mark.parametrize("max_tokens", [5, 20, 100])
    def test_pieces_join_back_to_the_original_text_without_replacement_chars(
        self, name, max_tokens
    ):
        from doc_ingest.core.chunker import _hard_split_tokens

        text = self.SAMPLES[name]
        pieces = _hard_split_tokens(text, max_tokens)
        assert "".join(pieces) == text  # 文字の欠落も重複も無い
        assert "�" not in "".join(pieces)

    @pytest.mark.parametrize("name", list(SAMPLES))
    @pytest.mark.parametrize("max_tokens", [5, 20, 100])
    def test_every_piece_fits_the_token_limit(self, name, max_tokens):
        from doc_ingest.core.chunker import _hard_split_tokens, count_tokens

        for piece in _hard_split_tokens(self.SAMPLES[name], max_tokens):
            assert count_tokens(piece) <= max_tokens

    def test_each_piece_is_valid_utf8_on_its_own(self):
        from doc_ingest.core.chunker import _hard_split_tokens

        for piece in _hard_split_tokens(self.SAMPLES["japanese"], 7):
            piece.encode("utf-8")  # 例外にならない
            assert "�" not in piece

    def test_a_tiny_limit_still_makes_progress_and_keeps_characters_whole(self):
        """1 文字が複数トークンにまたがる状況で上限が 1 でも、無限ループせず文字を壊さない。"""
        from doc_ingest.core.chunker import _hard_split_tokens

        text = "日本語𠮷😀" * 3
        pieces = _hard_split_tokens(text, 1)
        assert "".join(pieces) == text and "�" not in "".join(pieces)

    def test_random_text_roundtrips(self):
        import random

        from doc_ingest.core.chunker import _hard_split_tokens, count_tokens

        rng = random.Random(7)
        alphabet = list("あいうえお漢字日本語abcXYZ 012\n😀🎉é")
        for _ in range(200):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 300)))
            limit = rng.choice([3, 7, 15, 50])
            pieces = _hard_split_tokens(text, limit)
            assert "".join(pieces) == text
            assert all(count_tokens(p) <= limit for p in pieces)

    def test_empty_text_gives_no_pieces(self):
        from doc_ingest.core.chunker import _hard_split_tokens

        assert _hard_split_tokens("", 10) == []

    def test_a_giant_japanese_paragraph_through_chunk_markdown_stays_intact(self):
        """入口 (chunk_markdown) からも、巨大な 1 段落の日本語が化けない。"""
        from doc_ingest.core.chunker import chunk_markdown

        para = "これは日本語の長い段落です。" * 400  # 1 つの段落で上限を大きく超える
        chunks = chunk_markdown("## 節\n" + para)
        assert len(chunks) > 1
        joined = "".join(c["text"] for c in chunks)
        assert "�" not in joined


class TestSpecialTokenStringsInText:
    """#395: 本文に <|endoftext|> 等があっても tiktoken の ValueError で失敗しない。"""

    SPECIALS: ClassVar[list[str]] = ["<|endoftext|>", "<|im_start|>", "<|fim_prefix|>"]

    @pytest.mark.parametrize("special", SPECIALS)
    def test_count_tokens_accepts_special_token_strings(self, special):
        assert count_tokens(f"a {special} b") > 0

    @pytest.mark.parametrize("special", SPECIALS)
    def test_chunk_markdown_keeps_the_special_token_string(self, special):
        chunks = chunk_markdown("## A\n" + "word " * 30 + f" {special} end")
        assert special in "".join(c["text"] for c in chunks)

    @pytest.mark.parametrize("special", SPECIALS)
    def test_chunk_text_keeps_the_special_token_string(self, special):
        chunks = chunk_text("word " * 30 + f" {special} end")
        assert special in "".join(c["text"] for c in chunks)

    @pytest.mark.parametrize("special", SPECIALS)
    @pytest.mark.parametrize("max_tokens", [3, 20])
    def test_hard_split_tokens_roundtrips(self, special, max_tokens):
        from doc_ingest.core.chunker import _hard_split_tokens

        text = f"word word {special} word {special}{special} end"
        assert "".join(_hard_split_tokens(text, max_tokens)) == text

    def test_oversized_paragraph_with_special_tokens_is_split_and_intact(self):
        text = ("word <|endoftext|> " * 300).strip()
        pieces = _split_by_tokens(text, 50)
        assert len(pieces) > 1
        assert "".join(pieces).count("<|endoftext|>") == text.count("<|endoftext|>")


class TestCapChunks:
    """1 文書のチャンク数に上限をかける (#224)。"""

    def test_default_cap_is_1000(self):
        from doc_ingest.core.config import load_settings

        assert load_settings({}).max_chunks_per_doc == 1000
        assert load_settings({"MAX_CHUNKS_PER_DOC": "7"}).max_chunks_per_doc == 7

    def test_exactly_at_the_cap_is_returned_unchanged_without_a_warning(self, mocker, caplog):
        from doc_ingest.core.chunker import cap_chunks

        override_settings(max_chunks_per_doc=3)
        chunks = [{"chunk_index": i} for i in range(3)]

        with caplog.at_level("WARNING"):
            assert cap_chunks(chunks, "doc") == chunks

        assert "MAX_CHUNKS_PER_DOC" not in caplog.text

    def test_over_the_cap_keeps_the_first_chunks_and_warns(self, mocker, caplog):
        from doc_ingest.core.chunker import cap_chunks

        override_settings(max_chunks_per_doc=3)
        chunks = [{"chunk_index": i} for i in range(10)]

        with caplog.at_level("WARNING"):
            capped = cap_chunks(chunks, "big.md")

        assert [c["chunk_index"] for c in capped] == [0, 1, 2]
        assert "big.md" in caplog.text and "MAX_CHUNKS_PER_DOC" in caplog.text


class TestChunkTextBoundsChunkSize:
    """#296: chunk_text は段落を結合するだけで上限が無く、長い段落(PDF の1ページ=1段落など)が
    e5 の 512 token を超えて埋め込みの末尾が黙って切れた(実 PDF で 1993 token のチャンク)。"""

    def test_a_very_long_paragraph_is_split_under_the_limit(self):
        text = " ".join(f"word{i}" for i in range(3000))  # 区切りの空行が無い1段落
        chunks = chunk_text(text)
        assert len(chunks) > 1
        assert max(count_tokens(c["text"]) for c in chunks) <= 512

    def test_accumulated_paragraphs_do_not_overshoot_the_limit(self):
        para = " ".join(f"w{i}" for i in range(180))  # 約360 token の段落を並べる
        chunks = chunk_text("\n\n".join([para] * 6))
        assert max(count_tokens(c["text"]) for c in chunks) <= 512

    def test_a_short_chunk_plus_a_large_paragraph_is_flushed_before_overshooting(self):
        """#351: 閾値(200)未満の段落の後に上限近い段落が来ると、足してから判定する実装では
        合計が 512 を超えた(199 + 400 = 599 token)。足す前に上限で確定する。"""
        small = " ".join(f"s{i}" for i in range(90))  # 200 未満
        big = " ".join(f"b{i}" for i in range(190))  # 400 未満
        assert count_tokens(small) < 200
        assert count_tokens(big) <= MAX_SECTION_TOKENS < count_tokens(small) + count_tokens(big)
        chunks = chunk_text(small + "\n\n" + big)
        assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
        assert max(count_tokens(c["text"]) for c in chunks) <= MAX_SECTION_TOKENS
        assert "s0" in chunks[0]["text"] and "b189" in chunks[-1]["text"]

    def test_many_short_paragraphs_do_not_overshoot_through_separators(self):
        """/code-review 指摘: 結合の区切り("\\n\\n")も token。段落の合計だけ数えると超える。"""
        text = "\n\n".join(["a b c"] * 300)
        chunks = chunk_text(text, chunk_tokens=1000)  # 閾値で確定せず、上限判定だけに任せる
        assert len(chunks) > 1
        assert max(count_tokens(c["text"]) for c in chunks) <= 512

    def test_a_tiny_leading_paragraph_is_merged_not_a_chunk_of_its_own(self):
        heading = "Chapter 1"
        big = " ".join(f"b{i}" for i in range(200))  # ちょうど 400 token
        assert count_tokens(heading) < 10
        assert count_tokens(big) <= MAX_SECTION_TOKENS
        assert count_tokens(heading) + count_tokens(big) > MAX_SECTION_TOKENS
        chunks = chunk_text(heading + "\n\n" + big)
        assert len(chunks) == 1
        assert chunks[0]["text"].startswith(heading)

    def test_no_text_is_lost_when_splitting(self):
        text = " ".join(f"word{i}" for i in range(3000))
        joined = " ".join(c["text"] for c in chunk_text(text))
        assert "word0" in joined and "word2999" in joined


class TestChunkTextKeepsAShortTail:
    """#366: 最後のチャンクが 10 token 未満だと捨てていた。直前のチャンクが閾値で確定済みだと、
    文書末尾の短い段落(「以上」・署名など)が索引に入らなかった。"""

    @staticmethod
    def _para(prefix: str, n: int) -> str:
        return " ".join(f"{prefix}{i}" for i in range(n))

    def test_a_short_tail_is_merged_into_the_previous_chunk_when_it_fits(self):
        body = self._para("a", 110)  # 閾値(200)を超えて確定する
        assert count_tokens(body) >= 200
        chunks = chunk_text(body + "\n\n以上")
        assert len(chunks) == 1
        assert chunks[0]["text"] == body + "\n\n以上"

    def test_a_short_tail_stays_its_own_chunk_when_merging_would_exceed_the_limit(self):
        big = self._para("b", 200)  # 上限ぎりぎりで、「以上」を結合すると超える
        assert count_tokens(big) <= MAX_SECTION_TOKENS < count_tokens(big + "\n\n以上")
        chunks = chunk_text(big + "\n\n以上")
        assert [c["text"] for c in chunks] == [big, "以上"]
        assert [c["chunk_index"] for c in chunks] == [0, 1]
        assert max(count_tokens(c["text"]) for c in chunks) <= MAX_SECTION_TOKENS

    @pytest.mark.parametrize("tail", ["---", "***", "。", "  　 "])
    def test_a_punctuation_only_tail_is_still_dropped_as_noise(self, tail):
        big = self._para("b", 200)
        chunks = chunk_text(big + "\n\n" + tail)
        assert [c["text"] for c in chunks] == [big]

    def test_a_text_that_is_only_a_short_paragraph_is_still_skipped(self):
        assert chunk_text("以上") == []


class TestSplitByTokensCountsSeparators:
    """#366: _split_by_tokens は段落の token 合計だけを数え、結合の区切り("\\n\\n")を数えなかった。
    短い段落が多いセクションで max_tokens を超えた(chunk_text は #365 で直済み)。"""

    @pytest.mark.parametrize("max_tokens", [MAX_SECTION_TOKENS, 300])
    def test_every_piece_of_many_short_paragraphs_fits(self, max_tokens):
        text = "\n\n".join(["a b c"] * 300)
        pieces = _split_by_tokens(text, max_tokens)
        assert len(pieces) > 1
        assert max(count_tokens(p) for p in pieces) <= max_tokens

    @pytest.mark.parametrize("max_tokens", [MAX_SECTION_TOKENS, 300])
    def test_chunk_markdown_sections_of_short_paragraphs_fit(self, max_tokens):
        md = "## Many\n" + "\n\n".join(["a b c"] * 300)
        chunks = chunk_markdown(md, max_section_tokens=max_tokens)
        assert len(chunks) > 1
        assert max(count_tokens(c["text"]) for c in chunks) <= max_tokens

    def test_no_paragraph_is_lost(self):
        paras = [f"p{i} x" for i in range(300)]
        pieces = _split_by_tokens("\n\n".join(paras), 100)
        assert "\n\n".join(pieces) == "\n\n".join(paras)


class TestChunkMarkdownKeepsShortSections:
    """10 token 未満の節・分割片を捨てない (#452)。"""

    LONG = "word " * 40

    def _all_text(self, chunks):
        return "\n".join(c["text"] for c in chunks)

    def test_adr_status_section_is_kept(self):
        md = f"# ADR 1\n\n## Context\n{self.LONG}\n\n## Status\nAccepted\n"
        assert "Accepted" in self._all_text(chunk_markdown(md))

    def test_short_section_merges_into_previous_chunk(self):
        md = f"## A\n{self.LONG}\n\n## 結論\n以上\n"
        chunks = chunk_markdown(md)
        assert len(chunks) == 1
        assert chunks[0]["text"].endswith("結論\n以上")
        assert chunks[0]["section"] == "A"

    def test_leading_short_section_merges_into_next_chunk(self):
        md = f"## Status\nAccepted\n\n## B\n{self.LONG}\n"
        chunks = chunk_markdown(md)
        assert len(chunks) == 1
        assert chunks[0]["text"].startswith("Status\nAccepted")
        assert "word" in chunks[0]["text"]

    def test_short_section_stays_standalone_when_merge_exceeds_limit(self):
        md = f"## A\n{self.LONG}\n\n## Status\nAccepted\n"
        limit = count_tokens(f"A\n{self.LONG}".strip()) + 2
        chunks = chunk_markdown(md, max_section_tokens=limit)
        assert len(chunks) == 2
        assert chunks[1]["text"] == "Status\nAccepted"
        assert [c["chunk_index"] for c in chunks] == [0, 1]

    def test_merge_into_previous_chunk_at_exact_limit_boundary(self):
        # #476: 結合後がちょうど上限なら結合し、1 token でも超えれば結合しない
        md = f"## A\n{self.LONG}\n\n## Status\nAccepted\n"
        merged = f"A\n{self.LONG}".strip() + "\n\n" + "Status\nAccepted"
        exact = count_tokens(merged)
        chunks = chunk_markdown(md, max_section_tokens=exact)
        assert len(chunks) == 1 and chunks[0]["text"] == merged
        assert len(chunk_markdown(md, max_section_tokens=exact - 1)) == 2

    def test_merge_leading_section_at_exact_limit_boundary(self):
        md = f"## Status\nAccepted\n\n## B\n{self.LONG}\n"
        merged = "Status\nAccepted\n\n" + f"B\n{self.LONG}".strip()
        exact = count_tokens(merged)
        chunks = chunk_markdown(md, max_section_tokens=exact)
        assert len(chunks) == 1 and chunks[0]["section"] == "B"
        assert len(chunk_markdown(md, max_section_tokens=exact - 1)) == 2

    def test_short_tail_of_split_section_is_kept(self):
        chunks = chunk_markdown("## S\n" + "x " * 105, max_section_tokens=100)
        assert sum(c["text"].count("x") for c in chunks) == 105
        assert all(count_tokens(c["text"]) <= 100 for c in chunks)

    def test_file_of_only_short_sections_is_not_empty(self):
        chunks = chunk_markdown("## Status\nAccepted\n\n## 結論\n以上\n")
        text = self._all_text(chunks)
        assert "Accepted" in text and "以上" in text
        assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))

    def test_symbol_only_short_sections_are_still_dropped(self):
        assert chunk_markdown("## --\n---\n\n## **\n") == []
        md = f"## A\n{self.LONG}\n\n## --\n"
        assert len(chunk_markdown(md)) == 1
        assert "--" not in chunk_markdown(md)[0]["text"]
