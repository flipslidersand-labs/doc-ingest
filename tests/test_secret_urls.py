"""#491: 秘密を含む URL を Jina・Anthropic・ログに出さない。"""

import logging

import pytest

from doc_ingest.core.url_guard import has_token_path, is_private_url

TOKEN = "Xk3j9Zq2LmN8vB4tR7yW"  # gitleaks:allow (テスト用の偽トークン)


@pytest.mark.parametrize(
    "url",
    [
        f"https://example.com/s/{TOKEN}/paper.pdf",
        "https://example.com/share/abc/paper.pdf",
        "https://example.com/shared/abc",
        f"https://example.com/files/{TOKEN}/paper.pdf",
        "https://example.com/dl/0123456789abcdef0123456789abcdef.pdf".replace(".pdf", ""),
        "https://example.com/paper.pdf?token=SECRET",
        "https://user:pw@example.com/paper.pdf",
        "https://host/index.php/s/AbCdEfGh1234567/download",
        "https://host/a/b/share/abc",
        "https://host/x/shared/abc/y",
    ],
)
def test_private_urls(url):
    assert is_private_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://arxiv.org/pdf/2301.12345v2.pdf",
        "https://example.com/papers/attention-is-all-you-need-for-everything.pdf",
        "https://example.com/s",
        "https://example.com/stats/2024",
        "https://example.com/post#frag",
        "https://example.com/abcdefghijklmnopqrstuvwxyz",
        "https://example.com/12345678901234567890123",
        "https://example.com/blog/introducing-claude-3-5-sonnet",
        "https://host/index.php/s",
        "https://host/a/s/",
    ],
)
def test_public_urls(url):
    assert not is_private_url(url)


def test_has_token_path_ignores_query():
    assert not has_token_path("https://example.com/p?token=SECRET")


class TestRenderRejectsSecretUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/p?sig=SECRET",
            "https://user:pw@example.com/p",
            "https://host/index.php/s/AbCdEfGh1234567/download",
            f"https://example.com/files/{TOKEN}/p",
        ],
    )
    def test_not_sent_to_jina_and_failed(self, mocker, caplog, url):
        mocker.patch("doc_ingest.ingest.external.assert_safe_url")
        fetch = mocker.patch("doc_ingest.ingest.external._fetch_with_retry")
        from doc_ingest.ingest.external import _fetch_source

        source = {"url": url, "render": True, "type": "external-api"}
        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            result = _fetch_source(source, force=False, now="n")

        assert result.status == "failed"
        fetch.assert_not_called()
        assert "SECRET" not in caplog.text
        assert "pw" not in caplog.text


PATH_TOKEN_URLS = [
    "https://host/index.php/s/AbCdEfGh1234567/download",  # gitleaks:allow
    f"https://example.com/files/{TOKEN}/p.pdf",
    f"https://example.com/share/{TOKEN}/post",
]


class TestPathTokenIsRedactedInLogs:
    @pytest.mark.parametrize("url", PATH_TOKEN_URLS)
    def test_log_url_hides_path(self, url):
        from doc_ingest.core.url_guard import log_url

        out = log_url(url)
        assert out.startswith(url.split("/")[0] + "//" + url.split("/")[2])
        assert "AbCdEfGh1234567" not in out  # gitleaks:allow
        assert TOKEN not in out

    def test_log_url_public_unchanged(self):
        from doc_ingest.core.url_guard import log_url, strip_url

        for url in ["https://example.com/docs/page?x=1", "https://example.com/blog/intro-3-5"]:
            assert log_url(url) == strip_url(url)

    @pytest.mark.parametrize("url", PATH_TOKEN_URLS)
    def test_render_rejection_log(self, mocker, caplog, url):
        mocker.patch("doc_ingest.ingest.external.assert_safe_url")
        mocker.patch("doc_ingest.ingest.external._fetch_with_retry")
        from doc_ingest.ingest.external import _fetch_source

        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            _fetch_source({"url": url, "render": True}, force=False, now="n")

        assert caplog.text
        assert TOKEN not in caplog.text
        assert "AbCdEfGh1234567" not in caplog.text  # gitleaks:allow

    @pytest.mark.parametrize("url", PATH_TOKEN_URLS)
    def test_fetch_failure_log(self, mocker, caplog, url):
        mocker.patch("doc_ingest.ingest.external.assert_safe_url")
        mocker.patch("doc_ingest.ingest.external._fetch_with_retry", return_value=None)
        from doc_ingest.ingest.external import _fetch_source

        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            result = _fetch_source({"url": url}, force=False, now="n")

        assert result.status == "failed"
        assert caplog.text
        assert TOKEN not in caplog.text
        assert "AbCdEfGh1234567" not in caplog.text  # gitleaks:allow

    @pytest.mark.parametrize("url", PATH_TOKEN_URLS)
    def test_http_error_line(self, url):
        """cli.py prints describe_http_error to stderr / cron logs (#515)."""
        import httpx

        from doc_ingest.core.url_guard import describe_http_error

        req = httpx.Request("GET", url)
        exc = httpx.HTTPStatusError("boom", request=req, response=httpx.Response(403, request=req))
        out = describe_http_error(exc)
        assert out.startswith("HTTP 403 Forbidden: ")
        assert TOKEN not in out
        assert "AbCdEfGh1234567" not in out  # gitleaks:allow


class TestPathTokenIsRedactedInIngestLogs:
    URL = f"https://example.com/s/{TOKEN}/paper.pdf"

    def _pdf_mocks(self, mocker, text, chunks=None):
        mocker.patch("doc_ingest.ingest.pdf.safe_download")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=text)
        replace = mocker.patch("doc_ingest.ingest.pdf.replace_points")
        mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")
        if chunks is not None:
            mocker.patch("doc_ingest.ingest.pdf.chunk_text", return_value=chunks)
        return replace

    def test_pdf_ingested_log(self, mocker, caplog):
        replace = self._pdf_mocks(mocker, "text " * 50)
        from doc_ingest.ingest.pdf import ingest_pdf

        with caplog.at_level(logging.DEBUG):
            ingest_pdf(self.URL)

        assert "ingested" in caplog.text
        assert TOKEN not in caplog.text
        # payload は strip_url のまま (パスは残す)
        assert replace.call_args.args[3][0]["source_url"] == self.URL

    def test_pdf_empty_text_log(self, mocker, caplog):
        self._pdf_mocks(mocker, "  ")
        from doc_ingest.ingest.pdf import ingest_pdf

        with caplog.at_level(logging.DEBUG):
            ingest_pdf(self.URL)

        assert "no text extracted" in caplog.text
        assert TOKEN not in caplog.text

    def test_pdf_no_chunks_log(self, mocker, caplog):
        self._pdf_mocks(mocker, "text " * 50, chunks=[])
        from doc_ingest.ingest.pdf import ingest_pdf

        with caplog.at_level(logging.DEBUG):
            ingest_pdf(self.URL)

        assert "no chunks produced" in caplog.text
        assert TOKEN not in caplog.text

    def test_blog_ingested_log(self, mocker, caplog):
        mocker.patch("doc_ingest.ingest.arxiv.assert_safe_url")
        resp = mocker.Mock(text="plain body", headers={"content-type": "text/plain"})
        resp.content = b"plain body"
        mocker.patch("doc_ingest.ingest.arxiv.safe_get", return_value=resp)
        mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="d")
        upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")
        from doc_ingest.ingest.arxiv import ingest_arxiv

        url = f"https://example.com/share/{TOKEN}/post"
        with caplog.at_level(logging.DEBUG):
            ingest_arxiv(url)

        assert "ingested" in caplog.text
        assert TOKEN not in caplog.text
        assert upsert.call_args.args[1][0]["source_url"] == url


class TestPathTokenIsLocalOnly:
    def test_pdf_url(self, mocker):
        mocker.patch("doc_ingest.ingest.pdf.safe_download")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value="text " * 50)
        mocker.patch("doc_ingest.ingest.pdf.replace_points")
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")
        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(f"https://example.com/s/{TOKEN}/paper.pdf")

        assert distill.call_count > 0
        assert all(c.kwargs["local_only"] is True for c in distill.call_args_list)

    def test_blog_url(self, mocker):
        mocker.patch("doc_ingest.ingest.arxiv.assert_safe_url")
        resp = mocker.Mock(text="plain body", headers={"content-type": "text/plain"})
        resp.content = b"plain body"
        mocker.patch("doc_ingest.ingest.arxiv.safe_get", return_value=resp)
        web = mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="d")
        mocker.patch("doc_ingest.ingest.arxiv.upsert")
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv(f"https://example.com/share/{TOKEN}/post")

        assert web.call_args.kwargs["local_only"] is True


def test_pipeline_failure_log_has_no_response_body(mocker, tmp_path, caplog):
    from doc_ingest.core.ingest_pipeline import ingest_markdown_files

    f = tmp_path / "a.md"
    f.write_text("## S\n" + "content " * 20)
    body = "secret-response-body https://qdrant.example/c?api-key=SECRET"
    mocker.patch("doc_ingest.core.ingest_pipeline._ingest_one", side_effect=RuntimeError(body))

    with caplog.at_level(logging.WARNING):
        ingest_markdown_files(
            [f],
            collection="col",
            source_label="label",
            distill_fn=lambda t: "D",
            git_sha="sha",
            now="2026-11-01T00:00:00+00:00",
        )

    assert "RuntimeError" in caplog.text
    assert "SECRET" not in caplog.text


def test_pipeline_failure_log_has_no_qdrant_response_body(mocker, tmp_path, caplog):
    from qdrant_client.http.exceptions import UnexpectedResponse

    from doc_ingest.core.ingest_pipeline import ingest_markdown_files

    f = tmp_path / "a.md"
    f.write_text("## S\n" + "content " * 20)
    exc = UnexpectedResponse(500, "Server Error", b"LEAKED-BODY-TEXT", None)
    mocker.patch("doc_ingest.core.ingest_pipeline._ingest_one", side_effect=exc)

    with caplog.at_level(logging.WARNING):
        ingest_markdown_files(
            [f],
            collection="col",
            source_label="label",
            distill_fn=lambda t: "D",
            git_sha="sha",
            now="2026-11-01T00:00:00+00:00",
        )

    assert "UnexpectedResponse" in caplog.text
    assert "500" in caplog.text
    assert "LEAKED-BODY-TEXT" not in caplog.text


def test_pdf_text_passes_filetype(mocker, tmp_path):
    opener = mocker.patch("pymupdf.open")
    opener.return_value.__enter__.return_value = []
    from doc_ingest.core.pdf_text import extract_pdf_text

    extract_pdf_text(tmp_path / "x.pdf")

    assert opener.call_args.kwargs["filetype"] == "pdf"
