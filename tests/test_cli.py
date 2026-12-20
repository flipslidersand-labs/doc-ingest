"""Tests for cli.py — smoke tests via click.testing.CliRunner."""

from typing import ClassVar

import pytest
from click.testing import CliRunner

from doc_ingest.cli import main
from doc_ingest.core.ingest_pipeline import IngestResult
from doc_ingest.core.url_guard import UnsafeURLError
from tests.conftest import override_settings


class TestHelp:
    def test_root_help(self):
        result = CliRunner().invoke(main, ["--help"])
        assert result.exit_code == 0

    def test_arxiv_help(self):
        assert CliRunner().invoke(main, ["arxiv", "--help"]).exit_code == 0

    def test_design_help(self):
        assert CliRunner().invoke(main, ["design", "--help"]).exit_code == 0

    def test_notes_help(self):
        assert CliRunner().invoke(main, ["notes", "--help"]).exit_code == 0

    def test_sync_help(self):
        assert CliRunner().invoke(main, ["sync", "--help"]).exit_code == 0

    def test_search_help(self):
        assert CliRunner().invoke(main, ["search", "--help"]).exit_code == 0

    def test_list_help(self):
        assert CliRunner().invoke(main, ["list", "--help"]).exit_code == 0

    def test_pdf_help(self):
        assert CliRunner().invoke(main, ["pdf", "--help"]).exit_code == 0


class TestSyncCommand:
    def test_sync_calls_sync_external(self, mocker):
        mock_sync = mocker.patch("doc_ingest.cli.sync_external", return_value=0)
        CliRunner().invoke(main, ["sync"])
        mock_sync.assert_called_once_with(force=False, dry_run=False, prune=False)

    def test_sync_force_flag(self, mocker):
        mock_sync = mocker.patch("doc_ingest.cli.sync_external", return_value=0)
        CliRunner().invoke(main, ["sync", "--force"])
        mock_sync.assert_called_once_with(force=True, dry_run=False, prune=False)

    def test_sync_dry_run_flag(self, mocker):
        mock_sync = mocker.patch("doc_ingest.cli.sync_external", return_value=0)
        CliRunner().invoke(main, ["sync", "--dry-run"])
        mock_sync.assert_called_once_with(force=False, dry_run=True, prune=False)

    def test_sync_prune_flag(self, mocker):
        mock_sync = mocker.patch("doc_ingest.cli.sync_external", return_value=0)
        CliRunner().invoke(main, ["sync", "--prune"])
        mock_sync.assert_called_once_with(force=False, dry_run=False, prune=True)


class TestSearchCommand:
    def test_search_calls_qdrant_search(self, mocker):
        mock_search = mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        CliRunner().invoke(main, ["search", "Claude API"])
        mock_search.assert_called_once()
        args = mock_search.call_args[0]
        assert args[1] == "Claude API"

    def test_search_no_results_prints_message(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "nothing"])
        assert "No results" in result.output

    def test_search_collection_option(self, mocker):
        mock_search = mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        CliRunner().invoke(main, ["search", "q", "--collection", "research"])
        assert mock_search.call_args[0][0] == "research"

    def test_search_default_collection_is_external_docs(self, mocker):
        mock_search = mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        CliRunner().invoke(main, ["search", "q"])
        assert mock_search.call_args[0][0] == "external-docs"

    def test_search_shows_origin_for_file_path_and_arxiv_id(self, mocker):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[
                {"file_path": "repo/CLAUDE.md", "text": "a", "score": 0.5},
                {"arxiv_id": "2401.00001", "text": "b", "score": 0.4},
            ],
        )
        result = CliRunner().invoke(main, ["search", "q"])
        assert "repo/CLAUDE.md" in result.output
        assert "2401.00001" in result.output

    def test_search_with_results_prints_source(self, mocker):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[
                {
                    "score": 0.9,
                    "source_url": "https://example.com",
                    "text": "some content",
                }
            ],
        )
        result = CliRunner().invoke(main, ["search", "q"])
        assert "https://example.com" in result.output

    def test_search_nugget_flag_calls_apply_nuggets(self, mocker):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[
                {"score": 0.5, "source_url": "https://example.com", "text": "full chunk"}
            ],
        )
        mock_nuggets = mocker.patch(
            "doc_ingest.core.nugget.apply_nuggets",
            return_value=[
                {"score": 0.5, "source_url": "https://example.com", "text": "nugget only"}
            ],
        )
        result = CliRunner().invoke(main, ["search", "q", "--nugget", "--nugget-k", "2"])

        mock_nuggets.assert_called_once()
        args, kwargs = mock_nuggets.call_args
        assert args[0] == "q"
        assert kwargs.get("top_k") == 2
        assert "nugget only" in result.output

    def test_search_without_nugget_flag_skips_apply_nuggets(self, mocker):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[
                {"score": 0.5, "source_url": "https://example.com", "text": "full chunk"}
            ],
        )
        mock_nuggets = mocker.patch("doc_ingest.core.nugget.apply_nuggets")
        CliRunner().invoke(main, ["search", "q"])
        mock_nuggets.assert_not_called()

    def test_search_section_is_displayed_when_present(self, mocker):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[
                {
                    "score": 0.9,
                    "source_url": "https://example.com",
                    "section": "Introduction",
                    "text": "some content",
                }
            ],
        )
        result = CliRunner().invoke(main, ["search", "q"])
        assert "section: Introduction" in result.output

    def test_search_section_line_omitted_when_absent(self, mocker):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[
                {
                    "score": 0.9,
                    "source_url": "https://example.com",
                    "text": "some content",
                }
            ],
        )
        result = CliRunner().invoke(main, ["search", "q"])
        assert "section:" not in result.output

    @staticmethod
    def _preview_line(mocker, text, nugget_source_len=None):
        """search を実行し、本文プレビュー行 (最終行) から先頭 4 空白を除いて返す。"""
        hit = {"score": 0.9, "source_url": "https://example.com", "text": text}
        args = ["search", "q"]
        if nugget_source_len is not None:
            hit["nugget_source_len"] = nugget_source_len
            args.append("--nugget")
            mocker.patch("doc_ingest.core.qdrant.search", return_value=[{**hit, "text": "full"}])
            mocker.patch("doc_ingest.core.nugget.apply_nuggets", return_value=[hit])
        else:
            mocker.patch("doc_ingest.core.qdrant.search", return_value=[hit])
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0
        line = result.output.splitlines()[-1]
        assert line.startswith("    ")
        return line[4:]

    @pytest.mark.parametrize(
        ("length", "expected_len", "ellipsis"),
        [(199, 199, False), (200, 200, False), (201, 200, True)],
    )
    def test_search_preview_truncates_at_200_chars(self, mocker, length, expected_len, ellipsis):
        preview = self._preview_line(mocker, "a" * length)
        assert preview == "a" * expected_len + ("…" if ellipsis else "")

    def test_search_preview_newlines_become_spaces_on_one_line(self, mocker):
        preview = self._preview_line(mocker, "line1\nline2\nline3")
        assert preview == "line1 line2 line3"

    def test_search_preview_newline_within_first_200_chars_of_long_text(self, mocker):
        preview = self._preview_line(mocker, "a\n" + "b" * 300)
        assert preview == "a " + "b" * 198 + "…"

    def test_search_nugget_appends_source_len_note_without_ellipsis(self, mocker):
        preview = self._preview_line(mocker, "c" * 250, nugget_source_len=1234)
        assert preview == "c" * 200 + " (nugget from 1234c)"
        assert "…" not in preview

    def test_search_nugget_short_text_has_note_only(self, mocker):
        preview = self._preview_line(mocker, "short nugget", nugget_source_len=50)
        assert preview == "short nugget (nugget from 50c)"

    def test_search_nugget_source_len_zero_has_no_note(self, mocker):
        # 現仕様: nugget_source_len=0 は falsy で注記なし。長文なら通常の '…' 判定に落ちる。
        short = self._preview_line(mocker, "short nugget", nugget_source_len=0)
        assert short == "short nugget"
        long = self._preview_line(mocker, "d" * 201, nugget_source_len=0)
        assert long == "d" * 200 + "…"
        assert "nugget from" not in long


class TestArxivCommand:
    def test_arxiv_calls_ingest_arxiv(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_arxiv")
        CliRunner().invoke(main, ["arxiv", "https://arxiv.org/abs/1706.03762"])
        mock_ingest.assert_called_once_with(
            "https://arxiv.org/abs/1706.03762", tags=[], allow_cloud=False
        )

    def test_arxiv_allow_cloud_flag_is_opt_in(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_arxiv")
        url = "https://example.com/blog?sig=x"
        CliRunner().invoke(main, ["arxiv", url, "--allow-cloud"])
        mock_ingest.assert_called_once_with(url, tags=[], allow_cloud=True)

    def test_arxiv_value_error_is_a_clear_message_not_a_traceback(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        mocker.patch(
            "doc_ingest.cli.ingest_arxiv", side_effect=ValueError("本文を抽出できませんでした: x")
        )
        result = CliRunner().invoke(main, ["arxiv", "https://example.com/blog"])
        assert result.exit_code != 0
        assert "本文を抽出できませんでした" in result.output
        assert "Traceback" not in result.output

    def test_arxiv_value_error_hides_url_query_and_control_chars(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        mocker.patch(
            "doc_ingest.cli.ingest_arxiv",
            side_effect=ValueError("bad https://example.com/p?sig=SECRET \x1b[31mred"),
        )
        result = CliRunner().invoke(main, ["arxiv", "https://example.com/blog"])
        assert result.exit_code != 0
        assert "SECRET" not in result.output
        assert "\x1b" not in result.output

    def test_pdf_unsafe_url_error_hides_url_query(self, mocker, tmp_path):
        mocker.patch(
            "doc_ingest.ingest.pdf.ingest_pdf",
            side_effect=UnsafeURLError("blocked https://example.com/a.pdf?sig=SECRET \x1b[31m"),
        )
        result = CliRunner().invoke(main, ["pdf", "https://example.com/a.pdf?sig=SECRET"])
        assert result.exit_code != 0
        assert "SECRET" not in result.output
        assert "\x1b" not in result.output

    def test_arxiv_tags_parsed(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_arxiv")
        CliRunner().invoke(main, ["arxiv", "https://arxiv.org/abs/1706.03762", "--tags", "ml,nlp"])
        mock_ingest.assert_called_once_with(
            "https://arxiv.org/abs/1706.03762", tags=["ml", "nlp"], allow_cloud=False
        )


class TestArxivValidation:
    def test_arxiv_rejects_no_scheme(self):
        result = CliRunner().invoke(main, ["arxiv", "arxiv.org/abs/1706.03762"])
        assert result.exit_code != 0
        assert "http" in result.output.lower() or "url" in result.output.lower()

    def test_arxiv_rejects_bare_id(self):
        result = CliRunner().invoke(main, ["arxiv", "1706.03762"])
        assert result.exit_code != 0

    def test_arxiv_accepts_https(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_arxiv")
        result = CliRunner().invoke(main, ["arxiv", "https://arxiv.org/abs/1706.03762"])
        assert result.exit_code == 0
        mock_ingest.assert_called_once()

    def test_arxiv_rejects_http(self):
        # http:// is no longer accepted — cli now shares doc_ingest.core.url_guard.assert_safe_url
        # with ingest_arxiv (#134), which requires https.
        result = CliRunner().invoke(main, ["arxiv", "http://example.com/paper"])
        assert result.exit_code != 0
        assert "https" in result.output.lower()

    def test_arxiv_rejects_private_address(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url", side_effect=UnsafeURLError("blocked"))
        result = CliRunner().invoke(main, ["arxiv", "https://internal.example/paper"])
        assert result.exit_code != 0
        assert "blocked" in result.output


class TestResolveFailure:
    """#420: 名前解決の失敗は usage エラーではなく、traceback なしの 1 行 + 終了コード 1。"""

    def test_arxiv_resolve_failure_exits_1_without_traceback(self, mocker):
        from doc_ingest.core.url_guard import ResolveError

        mocker.patch(
            "doc_ingest.cli.assert_safe_url", side_effect=ResolveError("Cannot resolve 'x.example'")
        )
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_arxiv")
        result = CliRunner().invoke(main, ["arxiv", "https://x.example/p"])
        assert result.exit_code == 1
        assert "Cannot resolve" in result.output
        assert "Traceback" not in result.output
        mock_ingest.assert_not_called()

    def test_pdf_resolve_failure_exits_1_without_traceback(self, mocker, tmp_path):
        from doc_ingest.core.url_guard import ResolveError

        mocker.patch(
            "doc_ingest.ingest.pdf.ingest_pdf",
            side_effect=ResolveError("Cannot resolve 'x.example'"),
        )
        result = CliRunner().invoke(main, ["pdf", "https://x.example/a.pdf"])
        assert result.exit_code == 1
        assert "Cannot resolve" in result.output
        assert "Traceback" not in result.output


class TestSearchLimitValidation:
    def test_search_limit_zero_rejected(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--limit", "0"])
        assert result.exit_code != 0

    def test_search_limit_negative_rejected(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--limit", "-1"])
        assert result.exit_code != 0

    def test_search_limit_over_100_rejected(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--limit", "101"])
        assert result.exit_code != 0

    def test_search_limit_1_accepted(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--limit", "1"])
        assert result.exit_code == 0


class TestSearchNuggetKValidation:
    def test_nugget_k_zero_rejected(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--nugget", "--nugget-k", "0"])
        assert result.exit_code != 0

    def test_nugget_k_negative_rejected(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--nugget", "--nugget-k", "-1"])
        assert result.exit_code != 0

    def test_nugget_k_1_accepted(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--nugget", "--nugget-k", "1"])
        assert result.exit_code == 0

    def test_search_limit_100_accepted(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.search", return_value=[])
        result = CliRunner().invoke(main, ["search", "q", "--limit", "100"])
        assert result.exit_code == 0


class TestPdfValidation:
    def test_pdf_missing_file_shows_error(self, mocker):
        mocker.patch("doc_ingest.ingest.pdf.ingest_pdf", side_effect=FileNotFoundError)
        result = CliRunner().invoke(main, ["pdf", "/nonexistent/path.pdf"])
        assert result.exit_code != 0
        assert "ファイルが見つかりません" in result.output or "Error" in result.output

    def test_pdf_calls_ingest_pdf(self, mocker):
        mock_ingest = mocker.patch("doc_ingest.ingest.pdf.ingest_pdf")
        CliRunner().invoke(main, ["pdf", "/some/file.pdf"])
        mock_ingest.assert_called_once_with("/some/file.pdf", tags=[], allow_cloud=False)

    def test_pdf_unsafe_url_shows_a_clear_error_not_a_traceback(self, mocker):
        from doc_ingest.core.url_guard import UnsafeURLError

        mocker.patch(
            "doc_ingest.ingest.pdf.ingest_pdf",
            side_effect=UnsafeURLError("blocked address 10.0.0.1"),
        )
        result = CliRunner().invoke(main, ["pdf", "https://10.0.0.1/a.pdf"])
        assert result.exit_code != 0
        assert "取り込めない URL" in result.output and "blocked address" in result.output
        assert "Traceback" not in result.output

    def test_pdf_permission_error_is_a_one_line_error_not_a_traceback(self, mocker):
        mocker.patch(
            "doc_ingest.ingest.pdf.ingest_pdf",
            side_effect=PermissionError("outside base: /etc/x.pdf"),
        )
        result = CliRunner().invoke(main, ["pdf", "/etc/x.pdf"])
        assert result.exit_code == 1
        assert result.output.startswith("Error:") and "outside base" in result.output
        assert "Traceback" not in result.output

    def test_pdf_malformed_url_is_a_one_line_error_not_a_traceback(self, mocker):
        mocker.patch(
            "doc_ingest.ingest.pdf.ingest_pdf",
            side_effect=ValueError("bad url https://h/a.pdf?token=SECRET"),
        )
        result = CliRunner().invoke(main, ["pdf", "http://["])
        assert result.exit_code == 1
        assert "Traceback" not in result.output
        assert "SECRET" not in result.output
        assert result.output.startswith("Error:")

    def test_pdf_allow_cloud_flag_is_opt_in(self, mocker):
        mock_ingest = mocker.patch("doc_ingest.ingest.pdf.ingest_pdf")
        CliRunner().invoke(main, ["pdf", "/some/file.pdf", "--allow-cloud"])
        mock_ingest.assert_called_once_with("/some/file.pdf", tags=[], allow_cloud=True)


def _failures():
    import xml.etree.ElementTree as ET

    import httpx

    from doc_ingest.core.distiller import DistillError
    from doc_ingest.core.embedding import EmbeddingError

    secret = "https://export.arxiv.org/api/query?id_list=1&api_key=SECRET"
    return [
        (DistillError(f"both backends failed at {secret}"), "both backends failed"),
        (EmbeddingError(f"embed failed {secret}"), "embed failed"),
        (httpx.ConnectError(f"connect failed {secret}"), "ConnectError"),
        (httpx.ReadTimeout("timed out"), "ReadTimeout"),
        (ET.ParseError("not well-formed (invalid token): line 1, column 0"), "ParseError"),
    ]


class TestIngestRuntimeFailures:
    """#393: DistillError / EmbeddingError / httpx.RequestError / ParseError は ClickException。"""

    def _check(self, result, expected):
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)  # ClickException 経由 (素の例外ではない)
        assert expected in result.output
        assert "Traceback" not in result.output
        assert "SECRET" not in result.output
        assert "api_key" not in result.output

    def test_arxiv_failures_exit_one_with_redacted_message(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        for exc, expected in _failures():
            mocker.patch("doc_ingest.cli.ingest_arxiv", side_effect=exc)
            result = CliRunner().invoke(main, ["arxiv", "https://arxiv.org/abs/1706.03762"])
            self._check(result, expected)

    def test_pdf_failures_exit_one_with_redacted_message(self, mocker):
        for exc, expected in _failures():
            mocker.patch("doc_ingest.ingest.pdf.ingest_pdf", side_effect=exc)
            result = CliRunner().invoke(main, ["pdf", "https://example.com/a.pdf"])
            self._check(result, expected)

    def test_bare_request_error_multiline_is_folded(self, mocker):
        import httpx

        mocker.patch("doc_ingest.cli.assert_safe_url")
        err = httpx.ConnectError("refused\nsecond line\r\n\tthird")
        mocker.patch("doc_ingest.cli.ingest_arxiv", side_effect=err)
        result = CliRunner().invoke(main, ["arxiv", "https://arxiv.org/abs/1706.03762"])
        assert result.exit_code == 1
        assert result.output.splitlines() == ["Error: ConnectError: refused second line third"]

    def test_verbose_logs_traceback_at_debug(self, mocker, caplog):
        import logging

        mocker.patch("doc_ingest.cli.assert_safe_url")
        from doc_ingest.core.distiller import DistillError

        mocker.patch("doc_ingest.cli.ingest_arxiv", side_effect=DistillError("boom"))
        with caplog.at_level(logging.DEBUG):
            result = CliRunner().invoke(main, ["-v", "arxiv", "https://arxiv.org/abs/1706.03762"])
        assert result.exit_code == 1
        assert any(r.exc_info for r in caplog.records)


def _http_status_error():
    import httpx

    request = httpx.Request("GET", "https://h/p?token=SECRET")
    return httpx.HTTPStatusError("x", request=request, response=httpx.Response(404))


class TestHttpStatusErrorConversion:
    """#400: httpx.HTTPStatusError は URL の query を伏せた 1 行の ClickException になる。"""

    def _check(self, result):
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)  # ClickException 経由
        assert "SECRET" not in result.output
        assert "token" not in result.output
        assert "Traceback" not in result.output
        lines = result.output.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith("Error:")
        assert "HTTP 404" in lines[0] and "https://h/p" in lines[0]

    def test_arxiv_http_status_error_is_redacted_one_line_error(self, mocker):
        mocker.patch("doc_ingest.cli.assert_safe_url")
        mocker.patch("doc_ingest.cli.ingest_arxiv", side_effect=_http_status_error())
        result = CliRunner().invoke(main, ["arxiv", "https://arxiv.org/abs/1706.03762"])
        self._check(result)

    def test_pdf_http_status_error_is_redacted_one_line_error(self, mocker):
        mocker.patch("doc_ingest.ingest.pdf.ingest_pdf", side_effect=_http_status_error())
        result = CliRunner().invoke(main, ["pdf", "https://example.com/a.pdf"])
        self._check(result)
        assert "取得に失敗しました" in result.output


class TestListCommand:
    def test_empty_prints_no_collections(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.list_collections", return_value=[])
        result = CliRunner().invoke(main, ["list"])
        assert result.exit_code == 0
        assert "No collections found." in result.output

    @staticmethod
    def _points_col(line: str) -> int:
        # index where the right-aligned points column (2nd field) ends
        second = line.split()[1]
        return line.index(second) + len(second)

    def test_columns_align_with_uneven_names(self, mocker):
        rows = [
            {"name": "docs", "points": 7, "last_ingested": "2026-09-01 00:00:00"},
            {"name": "external-docs-long", "points": 1234, "last_ingested": "—"},
        ]
        mocker.patch("doc_ingest.core.qdrant.list_collections", return_value=rows)
        result = CliRunner().invoke(main, ["list"])
        assert result.exit_code == 0
        lines = result.output.splitlines()
        assert lines[0].startswith("collection")
        ends = {self._points_col(line) for line in (lines[0], lines[2], lines[3])}
        assert len(ends) == 1  # header/rows share the same points column end

    def test_none_points_count_is_shown_as_question_mark(self, mocker):
        """#493: points_count が None でも TypeError で list 全体を落とさない。"""
        rows = [
            {"name": "docs", "points": None, "last_ingested": "—"},
            {"name": "notes", "points": 5, "last_ingested": "—"},
        ]
        mocker.patch("doc_ingest.core.qdrant.list_collections", return_value=rows)
        result = CliRunner().invoke(main, ["list"])
        assert result.exit_code == 0, result.output
        assert "docs" in result.output and "?" in result.output and "notes" in result.output

    def test_header_aligns_when_all_names_shorter_than_header(self, mocker):
        rows = [
            {"name": "docs", "points": 3, "last_ingested": "—"},
            {"name": "notes", "points": 42, "last_ingested": "—"},
        ]
        mocker.patch("doc_ingest.core.qdrant.list_collections", return_value=rows)
        result = CliRunner().invoke(main, ["list"])
        lines = result.output.splitlines()
        ends = {self._points_col(line) for line in (lines[0], lines[2], lines[3])}
        assert len(ends) == 1


class TestSearchTrust:
    """#225: 検索結果に出所の信頼度を出す。"""

    @staticmethod
    def _search(mocker, **payload):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[{"score": 0.9, "source_url": "https://e.com", "text": "t", **payload}],
        )
        return CliRunner().invoke(main, ["search", "q"]).output

    def test_trust_is_shown(self, mocker):
        assert "trust: external" in self._search(mocker, trust="external")
        assert "trust: internal" in self._search(mocker, trust="internal")

    def test_points_without_trust_show_unknown(self, mocker):
        assert "trust: unknown" in self._search(mocker)


class TestDesignCommand:
    """#263: design の FILE 引数の受け渡し (省略 = git フック経路 / 指定 = 単一ファイル)。"""

    def test_no_argument_passes_none(self, mocker):
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_design_docs", return_value=IngestResult())
        result = CliRunner().invoke(main, ["design"])
        assert result.exit_code == 0
        mock_ingest.assert_called_once_with(None)

    def test_file_argument_is_passed_as_given(self, mocker):
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_design_docs", return_value=IngestResult())
        result = CliRunner().invoke(main, ["design", "docs/a.md"])
        assert result.exit_code == 0
        mock_ingest.assert_called_once_with("docs/a.md")

    def test_does_not_call_notes_ingest(self, mocker):
        mocker.patch("doc_ingest.cli.ingest_design_docs", return_value=IngestResult())
        mock_notes = mocker.patch("doc_ingest.cli.ingest_notes", return_value=IngestResult())
        CliRunner().invoke(main, ["design", "docs/a.md"])
        mock_notes.assert_not_called()

    def test_path_outside_base_is_a_click_error(self, mocker, monkeypatch, tmp_path):
        # #447: PermissionError は ClickException (1 行) に変換される。
        base = tmp_path / "base"
        base.mkdir()
        monkeypatch.chdir(base)
        override_settings(doc_ingest_base_dir="")
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="sha")
        result = CliRunner().invoke(main, ["design", "../outside.md"])
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "outside the allowed base directory" in result.output


class TestNotesCommand:
    """#263: notes の FILE 引数の受け渡し (省略 = git フック経路 / 指定 = 単一ファイル)。"""

    def test_no_argument_passes_none(self, mocker):
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_notes", return_value=IngestResult())
        result = CliRunner().invoke(main, ["notes"])
        assert result.exit_code == 0
        mock_ingest.assert_called_once_with(None)

    def test_file_argument_is_passed_as_given(self, mocker):
        mock_ingest = mocker.patch("doc_ingest.cli.ingest_notes", return_value=IngestResult())
        result = CliRunner().invoke(main, ["notes", "10-projects/a.md"])
        assert result.exit_code == 0
        mock_ingest.assert_called_once_with("10-projects/a.md")

    def test_does_not_call_design_ingest(self, mocker):
        mocker.patch("doc_ingest.cli.ingest_notes", return_value=IngestResult())
        mock_design = mocker.patch("doc_ingest.cli.ingest_design_docs", return_value=IngestResult())
        CliRunner().invoke(main, ["notes", "10-projects/a.md"])
        mock_design.assert_not_called()

    def test_path_outside_base_is_a_click_error(self, mocker, monkeypatch, tmp_path):
        # design と同じく、PermissionError は ClickException (1 行) に変換される (#447)。
        base = tmp_path / "base"
        base.mkdir()
        monkeypatch.chdir(base)
        override_settings(doc_ingest_base_dir="")
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="sha")
        result = CliRunner().invoke(main, ["notes", "../outside.md"])
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "outside the allowed base directory" in result.output


class TestStartupConfig:
    def test_invalid_config_fails_at_startup(self, monkeypatch):
        from doc_ingest.core import config

        def bad():
            raise ValueError("EMBED_BATCH must be >= 1, got 0")

        monkeypatch.setattr(config, "load_settings", bad)
        config._settings = None
        result = CliRunner().invoke(main, ["list"])
        assert result.exit_code != 0
        assert "EMBED_BATCH" in result.output

    def test_core_env_module_removed(self):
        import importlib.util

        assert importlib.util.find_spec("doc_ingest.core.env") is None


class TestHelpWithInvalidConfig:
    """不正な設定でもサブコマンドの --help は出せる (group callback が先に走るため)。"""

    def _bad(self, monkeypatch):
        from doc_ingest.core import config

        def bad():
            raise ValueError("EMBED_BATCH must be >= 1, got 0")

        monkeypatch.setattr(config, "load_settings", bad)
        config._settings = None

    def test_subcommand_help_still_works(self, monkeypatch):
        self._bad(monkeypatch)
        for cmd in ("list", "sync", "search", "arxiv"):
            assert CliRunner().invoke(main, [cmd, "--help"]).exit_code == 0, cmd

    def test_non_help_invocation_still_fails(self, monkeypatch):
        self._bad(monkeypatch)
        assert CliRunner().invoke(main, ["list"]).exit_code != 0


class TestSearchSanitizesControlChars:
    def test_control_characters_from_payload_are_stripped(self, mocker):
        mocker.patch(
            "doc_ingest.core.qdrant.search",
            return_value=[
                {
                    "score": 0.9,
                    "source_url": "https://e.com/\x1b]0;pwn\x07x",
                    "section": "sec\x1b[31mRED\x9b",
                    "trust": "t\x1brust",
                    "text": "a\x1b[2Jb\x00c\td",
                }
            ],
        )
        result = CliRunner().invoke(main, ["search", "q"])
        assert result.exit_code == 0
        for ch in ("\x1b", "\x07", "\x9b", "\x00"):
            assert ch not in result.output
        assert "https://e.com/" in result.output
        assert "RED" in result.output
        assert "c\td" in result.output


class TestIngestFailureExitCode:
    """#332/#350: ファイル失敗は非ゼロ終了。蒸留スキップだけなら 0 + 警告 (件数は分けて出す)。"""

    # FILE は対象コレクションの target でなければ取り込み前に拒否される (#360)
    TARGET: ClassVar[dict[str, str]] = {"design": "CLAUDE.md", "notes": "10-projects/a.md"}

    def _run(self, mocker, tmp_path, monkeypatch, cmd, *, one_file, file=None):
        base = tmp_path / "base"
        (base / "10-projects").mkdir(parents=True)
        (base / "a.md").write_text("# t\nbody\n")
        for rel in self.TARGET.values():
            (base / rel).write_text("# t\nbody\n")
        monkeypatch.chdir(base)
        override_settings(doc_ingest_base_dir=str(base))
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="sha")
        mocker.patch("doc_ingest.core.ingest_pipeline._ingest_one", **one_file)
        return CliRunner().invoke(main, [cmd, file or self.TARGET[cmd]])

    def test_file_that_is_not_a_target_exits_nonzero_without_ingesting(
        self, mocker, tmp_path, monkeypatch
    ):
        from doc_ingest.core import ingest_pipeline

        result = self._run(mocker, tmp_path, monkeypatch, "design", one_file={}, file="a.md")
        assert result.exit_code == 1
        assert "1 file(s) failed" in result.output
        ingest_pipeline._ingest_one.assert_not_called()

    def test_design_file_failure_exits_nonzero(self, mocker, tmp_path, monkeypatch):
        result = self._run(
            mocker, tmp_path, monkeypatch, "design", one_file={"side_effect": RuntimeError("boom")}
        )
        assert result.exit_code == 1
        assert "1 file(s) failed" in result.output
        assert "0 chunk(s) skipped" in result.output

    def test_notes_file_failure_exits_nonzero(self, mocker, tmp_path, monkeypatch):
        result = self._run(
            mocker, tmp_path, monkeypatch, "notes", one_file={"side_effect": RuntimeError("boom")}
        )
        assert result.exit_code == 1
        assert "1 file(s) failed" in result.output

    def test_design_distill_skip_only_exits_zero_with_warning(self, mocker, tmp_path, monkeypatch):
        result = self._run(mocker, tmp_path, monkeypatch, "design", one_file={"return_value": 2})
        assert result.exit_code == 0
        assert "2 chunk(s) skipped" in result.output

    def test_notes_distill_skip_only_exits_zero_with_warning(self, mocker, tmp_path, monkeypatch):
        result = self._run(mocker, tmp_path, monkeypatch, "notes", one_file={"return_value": 3})
        assert result.exit_code == 0
        assert "3 chunk(s) skipped" in result.output

    def test_nothing_failed_is_silent_and_exits_zero(self, mocker, tmp_path, monkeypatch):
        result = self._run(mocker, tmp_path, monkeypatch, "design", one_file={"return_value": 0})
        assert result.exit_code == 0
        assert "skipped" not in result.output and "failed" not in result.output

    def test_file_failure_and_distill_skip_are_counted_separately(
        self, mocker, tmp_path, monkeypatch
    ):
        base = tmp_path / "base"
        base.mkdir()
        (base / "a.md").write_text("# t\nbody\n")
        (base / "b.md").write_text("# t\nbody\n")
        monkeypatch.chdir(base)
        override_settings(doc_ingest_base_dir=str(base))
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="sha")
        mocker.patch(
            "doc_ingest.core.ingest_pipeline._ingest_one", side_effect=[RuntimeError("boom"), 4]
        )
        mocker.patch(
            "doc_ingest.ingest.design_docs._changed_files",
            return_value=[base / "a.md", base / "b.md"],
        )
        result = CliRunner().invoke(main, ["design"])
        assert result.exit_code == 1
        assert "1 file(s) failed" in result.output
        assert "4 chunk(s) skipped" in result.output


class TestSyncExitCode:
    """#350: sync は失敗ソース (FetchResult.failed) があれば 1。skipped / dry-run は失敗ではない。"""

    def _run(self, mocker, results, args=("sync",), replace=None):
        from doc_ingest.ingest.external import FetchResult

        sources = [{"url": f"https://e.com/{i}"} for i in range(len(results))]
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=sources)
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.ingest.external._notify_discord")
        mocker.patch("doc_ingest.ingest.external.replace_points", **(replace or {}))
        made = [
            getattr(FetchResult, kind)(s["url"], s, *extra)
            for s, (kind, *extra) in zip(sources, results)
        ]
        mocker.patch(
            "doc_ingest.ingest.external._fetch_source",
            side_effect=lambda source, force, now: made[sources.index(source)],
        )
        return CliRunner().invoke(main, list(args))

    def test_failed_source_exits_one(self, mocker):
        result = self._run(mocker, [("failed",)])
        assert result.exit_code == 1
        assert "1 source(s) failed" in result.output

    def test_one_failure_among_successes_exits_one(self, mocker):
        result = self._run(mocker, [("skipped",), ("failed",), ("ready", "e", [{"id": "a"}])])
        assert result.exit_code == 1
        assert "1 source(s) failed" in result.output

    def test_skipped_only_exits_zero(self, mocker):
        """304 / 未変更 (FetchResult.skipped) は失敗ではない。"""
        result = self._run(mocker, [("skipped",), ("skipped",)])
        assert result.exit_code == 0
        assert "failed" not in result.output

    def test_synced_exits_zero(self, mocker):
        assert self._run(mocker, [("ready", "e", [{"id": "a"}])]).exit_code == 0

    def test_write_error_exits_one(self, mocker):
        result = self._run(
            mocker, [("ready", "e", [{"id": "a"}])], replace={"side_effect": RuntimeError("x")}
        )
        assert result.exit_code == 1

    def test_dry_run_without_failures_exits_zero(self, mocker):
        result = self._run(mocker, [("ready", "e", [{"id": "a"}])], args=("sync", "--dry-run"))
        assert result.exit_code == 0

    def test_dry_run_fetch_failure_still_exits_one(self, mocker):
        result = self._run(mocker, [("failed",)], args=("sync", "--dry-run"))
        assert result.exit_code == 1

    def test_fetch_exception_exits_one(self, mocker):
        mocker.patch(
            "doc_ingest.ingest.external._load_sources", return_value=[{"url": "https://e.com/x"}]
        )
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.ingest.external._notify_discord")
        mocker.patch("doc_ingest.ingest.external._fetch_source", side_effect=RuntimeError("boom"))
        assert CliRunner().invoke(main, ["sync"]).exit_code == 1


class TestQdrantFailures:
    """search / list の Qdrant 例外は終了コード 1 の 1 行にする (#449)。URL・本文は出さない。"""

    @staticmethod
    def _errors():
        import httpx
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

        url = "http://user:SECRETPW@qdrant.example:6333/c?api-key=SECRETQ"
        import pydantic

        class _Model(pydantic.BaseModel):
            n: int

        try:
            _Model.model_validate({"n": "SECRETBODY not-an-int"})
        except pydantic.ValidationError as validation_error:
            invalid = validation_error
        return [
            ResponseHandlingException(httpx.ConnectError(f"refused {url}")),
            ResponseHandlingException(invalid),
            UnexpectedResponse(
                401, "Unauthorized", b"body SECRETBODY " + url.encode(), httpx.Headers()
            ),
        ]

    @pytest.mark.parametrize("idx", [0, 1, 2])
    @pytest.mark.parametrize(
        ("target", "args"),
        [
            ("doc_ingest.core.qdrant.search", ["search", "q"]),
            ("doc_ingest.core.qdrant.list_collections", ["list"]),
        ],
    )
    def test_one_line_exit_one(self, mocker, idx, target, args):
        mocker.patch(target, side_effect=self._errors()[idx])
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "Traceback" not in result.output
        assert "SECRET" not in result.output
        assert len(result.output.strip().splitlines()) == 1
        assert result.output.startswith("Error:")

    @pytest.mark.parametrize(
        ("target", "args"),
        [
            ("doc_ingest.core.qdrant.search", ["search", "q"]),
            ("doc_ingest.core.qdrant.list_collections", ["list"]),
        ],
    )
    def test_multiline_connect_error_is_folded(self, mocker, target, args):
        import httpx
        from qdrant_client.http.exceptions import ResponseHandlingException

        err = ResponseHandlingException(httpx.ConnectError("refused\nsecond line\r\n\tthird"))
        mocker.patch(target, side_effect=err)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1
        assert result.output.splitlines() == [
            "Error: Qdrant error: ConnectError: refused second line third"
        ]

    @pytest.mark.parametrize("reason", [None, "", "   ", "\t\n"])
    @pytest.mark.parametrize(
        ("target", "args"),
        [
            ("doc_ingest.core.qdrant.search", ["search", "q"]),
            ("doc_ingest.core.qdrant.list_collections", ["list"]),
        ],
    )
    def test_missing_reason_phrase_omits_none(self, mocker, target, args, reason):
        import httpx
        from qdrant_client.http.exceptions import UnexpectedResponse

        mocker.patch(target, side_effect=UnexpectedResponse(500, reason, b"x", httpx.Headers()))
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1
        assert result.output.splitlines() == ["Error: Qdrant error: HTTP 500"]


class TestFileOutsideBase:
    """#447: base 外の --file はトレースバックではなく 1 行の ClickException (pdf と同じ書式)。"""

    @pytest.mark.parametrize("cmd", ["design", "notes"])
    def test_outside_base_file_is_one_line_error(self, tmp_path, monkeypatch, cmd):
        base = tmp_path / "base"
        base.mkdir()
        outside = tmp_path / "outside.md"
        outside.write_text("# t\nbody\n")
        monkeypatch.chdir(base)
        override_settings(doc_ingest_base_dir=str(base))
        result = CliRunner().invoke(main, [cmd, str(outside)])
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "Traceback" not in result.output
        assert result.output.startswith("Error: 読み込みが許可されていません")
        assert "outside the allowed base directory" in result.output
        assert len(result.output.strip().splitlines()) == 1
