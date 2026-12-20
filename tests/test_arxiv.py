"""Tests for doc_ingest/ingest/arxiv.py"""

import httpx
import pytest
import respx

ARXIV_API_RESPONSE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Attention Is All You Need</title>
    <summary>We propose a new architecture called the Transformer.</summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <published>2017-06-12T00:00:00Z</published>
  </entry>
</feed>"""

FAKE_PDF_BYTES = b"%PDF-1.4 fake"


class TestArxivId:
    def test_abs_url(self):
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id("https://arxiv.org/abs/1706.03762") == "1706.03762"

    def test_pdf_url(self):
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id("https://arxiv.org/pdf/1706.03762") == "1706.03762"

    def test_blog_url_returns_none(self):
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id("https://example.com/blog/post") is None

    def test_versioned_id_strips_version_suffix(self):
        # regex [\d.]+ stops before 'v2' — version suffix is intentionally dropped
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id("https://arxiv.org/abs/1706.03762v2") == "1706.03762"


class TestValidateArxivId:
    def test_valid_short_id(self):
        from doc_ingest.ingest.arxiv import _validate_arxiv_id

        assert _validate_arxiv_id("1706.03762") == "1706.03762"

    def test_valid_long_id(self):
        from doc_ingest.ingest.arxiv import _validate_arxiv_id

        assert _validate_arxiv_id("2301.12345") == "2301.12345"

    def test_valid_versioned_id(self):
        from doc_ingest.ingest.arxiv import _validate_arxiv_id

        assert _validate_arxiv_id("1706.03762v2") == "1706.03762v2"

    def test_invalid_id_raises(self):
        from doc_ingest.ingest.arxiv import _validate_arxiv_id

        with pytest.raises(ValueError, match="不正な arxiv_id"):
            _validate_arxiv_id("../../etc/passwd")

    def test_empty_id_raises(self):
        from doc_ingest.ingest.arxiv import _validate_arxiv_id

        with pytest.raises(ValueError, match="不正な arxiv_id"):
            _validate_arxiv_id("")

    def test_id_with_spaces_raises(self):
        from doc_ingest.ingest.arxiv import _validate_arxiv_id

        with pytest.raises(ValueError, match="不正な arxiv_id"):
            _validate_arxiv_id("1706.03762 extra")


class TestFetchArxiv:
    @respx.mock
    def test_parses_metadata(self):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=ARXIV_API_RESPONSE)
        )
        from doc_ingest.ingest.arxiv import _fetch_arxiv

        meta = _fetch_arxiv("1706.03762")
        assert meta["title"] == "Attention Is All You Need"
        assert "Transformer" in meta["abstract"]
        assert "Ashish Vaswani" in meta["authors"]
        assert meta["published_date"] == "2017-06-12"

    @respx.mock
    def test_empty_feed_raises_value_error(self):
        """Empty feed (no entry elements) should raise ValueError immediately."""
        respx.get("https://export.arxiv.org/api/query?id_list=0000.00000").mock(
            return_value=httpx.Response(
                200, text='<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'
            )
        )
        from doc_ingest.ingest.arxiv import _fetch_arxiv

        with pytest.raises(ValueError, match="0000.00000 が見つかりません"):
            _fetch_arxiv("0000.00000")

    @respx.mock
    def test_invalid_id_rejected_before_request(self):
        """Malformed arxiv_id should raise before any HTTP call is made."""
        from doc_ingest.ingest.arxiv import _fetch_arxiv

        with pytest.raises(ValueError, match="不正な arxiv_id"):
            _fetch_arxiv("bad/id/../etc")

    @respx.mock
    def test_cdata_and_entities_parsed_correctly(self):
        """xml.etree handles XML entities correctly unlike regex."""
        xml_with_entities = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>A &amp; B &lt;paper&gt;</title>
    <summary>Uses &lt;attention&gt; mechanism.</summary>
    <author><name>Author One</name></author>
    <published>2023-01-15T00:00:00Z</published>
  </entry>
</feed>"""
        respx.get("https://export.arxiv.org/api/query?id_list=2301.00001").mock(
            return_value=httpx.Response(200, text=xml_with_entities)
        )
        from doc_ingest.ingest.arxiv import _fetch_arxiv

        meta = _fetch_arxiv("2301.00001")
        assert meta["title"] == "A & B <paper>"
        assert "<attention>" in meta["abstract"]


class TestFetchPdfText:
    @respx.mock
    def test_fetch_failure_returns_empty(self):
        respx.get("https://arxiv.org/pdf/1706.03762").mock(return_value=httpx.Response(404))
        from doc_ingest.ingest.arxiv import _fetch_pdf_text

        result = _fetch_pdf_text("1706.03762")
        assert result == ""

    def test_network_error_returns_empty(self, mocker):
        mocker.patch(
            "doc_ingest.ingest.arxiv.safe_download", side_effect=httpx.RequestError("timeout")
        )
        from doc_ingest.ingest.arxiv import _fetch_pdf_text

        result = _fetch_pdf_text("1706.03762")
        assert result == ""


class TestIngestArxiv:
    @respx.mock
    def test_arxiv_url_calls_upsert(self, mocker):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=ARXIV_API_RESPONSE)
        )
        mocker.patch("doc_ingest.ingest.arxiv._fetch_pdf_text", return_value="full paper text")
        mocker.patch("doc_ingest.ingest.arxiv.distill_paper", return_value="distilled")
        mock_upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")

        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://arxiv.org/abs/1706.03762", tags=["ml"])

        mock_upsert.assert_called_once()
        points = mock_upsert.call_args[0][1]
        assert len(points) == 1
        assert points[0]["source"] == "arxiv"
        assert points[0]["trust"] == "external"
        assert points[0]["arxiv_id"] == "1706.03762"
        assert points[0]["tags"] == ["ml"]

    @respx.mock
    def test_blog_url_calls_upsert(self, mocker):
        respx.get("https://example.com/blog/post").mock(
            return_value=httpx.Response(200, text="<html><body>great post</body></html>")
        )
        mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="distilled blog")
        mock_upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")

        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/blog/post")

        mock_upsert.assert_called_once()
        points = mock_upsert.call_args[0][1]
        assert points[0]["source"] == "blog"
        assert points[0]["trust"] == "external"
        assert points[0]["source_url"] == "https://example.com/blog/post"

    @respx.mock
    def test_pdf_fetch_failure_falls_back_to_abstract(self, mocker):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=ARXIV_API_RESPONSE)
        )
        mocker.patch("doc_ingest.ingest.arxiv._fetch_pdf_text", return_value="")
        mock_distill = mocker.patch(
            "doc_ingest.ingest.arxiv.distill_paper", return_value="abstract only"
        )
        mock_upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")

        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://arxiv.org/abs/1706.03762")

        mock_distill.assert_called_once()
        mock_upsert.assert_called_once()

    @respx.mock
    def test_deterministic_id_for_same_arxiv(self, mocker):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=ARXIV_API_RESPONSE)
        )
        mocker.patch("doc_ingest.ingest.arxiv._fetch_pdf_text", return_value="")
        mocker.patch("doc_ingest.ingest.arxiv.distill_paper", return_value="d")
        mock_upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")

        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://arxiv.org/abs/1706.03762")
        id1 = mock_upsert.call_args[0][1][0]["id"]

        mock_upsert.reset_mock()
        ingest_arxiv("https://arxiv.org/abs/1706.03762")
        id2 = mock_upsert.call_args[0][1][0]["id"]

        assert id1 == id2


class TestArxivIdFormats:
    """#219: `.pdf` 付き URL で ID の末尾にドットが残り、_validate_arxiv_id がクラッシュしていた。"""

    @pytest.mark.parametrize(
        "url",
        [
            "https://arxiv.org/abs/1706.03762",
            "https://arxiv.org/pdf/1706.03762",
            "https://arxiv.org/pdf/1706.03762.pdf",
            "https://arxiv.org/pdf/1706.03762v5.pdf",
            "https://arxiv.org/abs/1706.03762v2",
            "https://arxiv.org/abs/1706.03762?context=cs",
            "https://arxiv.org/abs/1706.03762/",
            "https://www.arxiv.org/abs/1706.03762#section",
        ],
    )
    def test_all_common_url_shapes_give_the_bare_id(self, url):
        from doc_ingest.ingest.arxiv import _arxiv_id, _validate_arxiv_id

        assert _arxiv_id(url) == "1706.03762"
        _validate_arxiv_id(_arxiv_id(url))  # 以前は '1706.03762.' で ValueError

    def test_five_digit_ids(self):
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id("https://arxiv.org/pdf/2401.12345.pdf") == "2401.12345"
        assert _arxiv_id("https://arxiv.org/abs/2401.1234v3") == "2401.1234"

    @pytest.mark.parametrize(
        "url",
        [
            "https://arxiv.org/abs/1706.037621234",  # 桁が多すぎる: 黙って切り詰めない
            "https://arxiv.org/abs/170.03762",
            "https://arxiv.org/abs/",
            "https://example.com/arxiv.org/blog",
        ],
    )
    def test_malformed_ids_are_not_extracted(self, url):
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id(url) is None

    @respx.mock
    def test_pdf_suffix_url_ingests_end_to_end(self, mocker):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=ARXIV_API_RESPONSE)
        )
        mocker.patch("doc_ingest.ingest.arxiv._fetch_pdf_text", return_value="")
        mocker.patch("doc_ingest.ingest.arxiv.distill_paper", return_value="d")
        up = mocker.patch("doc_ingest.ingest.arxiv.upsert")

        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://arxiv.org/pdf/1706.03762.pdf")

        assert up.call_args[0][1][0]["arxiv_id"] == "1706.03762"


ARTICLE_HTML = """<!doctype html><html><head><title>Post</title>
<style>.nav{color:red}</style><script>var tracker = 'SCRIPT-NOISE';</script></head>
<body><nav>Home | About | NAV-NOISE</nav>
<article><h1>Why retries need jitter</h1>
<p>Exponential backoff spreads retries over time, but when many clients fail together they also
retry together. Adding random jitter to each delay breaks that synchronisation and keeps the
recovering service from being hit by a thundering herd of simultaneous requests.</p>
<p>The simplest scheme is full jitter: pick a random delay between zero and the exponential cap.
It trades a slightly longer average wait for a much flatter load curve on the server side.</p>
</article><footer>Copyright FOOTER-NOISE</footer></body></html>"""


class TestIngestBlog:
    """#219: ブログ取り込みはリダイレクトを追い、生 HTML ではなく抽出した本文を要約する。"""

    @pytest.fixture(autouse=True)
    def _hermetic(self, mocker):
        """ホスト名は公開 IP に解決させる。IP リテラルはそのまま判定させる (内部アドレスを公開扱いにしない)。"""
        import ipaddress
        import socket

        def fake_getaddrinfo(host, *a, **k):
            try:
                ipaddress.ip_address(host)
                addr = host
            except ValueError:
                addr = "93.184.216.34"
            family = socket.AF_INET6 if ":" in addr else socket.AF_INET
            return [(family, None, None, None, (addr, 0))]

        mocker.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo)
        self.distill = mocker.patch(
            "doc_ingest.ingest.arxiv.distill_webpage", return_value="distilled"
        )
        self.upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")
        with respx.mock:  # 未登録のリクエストは実ネットワークに出さず即失敗
            yield

    def _ingest(self, url="https://example.com/blog/post"):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv(url)

    def test_html_is_reduced_to_the_article_before_summarising(self):
        respx.get("https://example.com/blog/post").mock(
            return_value=httpx.Response(
                200, text=ARTICLE_HTML, headers={"content-type": "text/html; charset=utf-8"}
            )
        )
        self._ingest()
        body = self.distill.call_args[0][0]
        assert "full jitter" in body and "thundering herd" in body
        for noise in ("SCRIPT-NOISE", "NAV-NOISE", "FOOTER-NOISE", "<script", "<html", "<nav"):
            assert noise not in body

    def test_a_redirect_to_the_canonical_url_is_followed(self):
        respx.get("https://example.com/blog/post").mock(
            return_value=httpx.Response(301, headers={"location": "https://example.com/blog/post/"})
        )
        respx.get("https://example.com/blog/post/").mock(
            return_value=httpx.Response(
                200, text=ARTICLE_HTML, headers={"content-type": "text/html"}
            )
        )
        self._ingest()
        self.upsert.assert_called_once()
        assert self.upsert.call_args[0][1][0]["source_url"] == "https://example.com/blog/post"

    def test_a_redirect_to_an_internal_host_is_blocked_and_not_requested(self):
        from doc_ingest.core.url_guard import UnsafeURLError

        respx.get("https://example.com/blog/post").mock(
            return_value=httpx.Response(302, headers={"location": "https://192.168.1.1/admin"})
        )
        internal = respx.get("https://192.168.1.1/admin").mock(return_value=httpx.Response(200))
        with pytest.raises(UnsafeURLError):
            self._ingest()
        assert not internal.called
        self.upsert.assert_not_called()

    def test_markdown_and_plain_text_are_passed_through_unchanged(self):
        md = "# Title\n\nSome *markdown* body that is not HTML.\n"
        respx.get("https://example.com/blog/post").mock(
            return_value=httpx.Response(200, text=md, headers={"content-type": "text/markdown"})
        )
        self._ingest()
        assert self.distill.call_args[0][0] == md

    def test_html_with_no_extractable_article_fails_loudly_and_ingests_nothing(self):
        respx.get("https://example.com/blog/post").mock(
            return_value=httpx.Response(
                200,
                text="<!doctype html><html><head><title>x</title></head><body></body></html>",
                headers={"content-type": "text/html"},
            )
        )
        with pytest.raises(ValueError, match="本文を抽出できません"):
            self._ingest()
        self.distill.assert_not_called()
        self.upsert.assert_not_called()

    def test_http_error_status_propagates(self):
        respx.get("https://example.com/blog/post").mock(return_value=httpx.Response(404))
        with pytest.raises(httpx.HTTPStatusError):
            self._ingest()
        self.upsert.assert_not_called()


class TestFetchPdfTextIsBounded:
    """#224: arxiv の PDF は httpx.get で全量を読み、全ページを get_text していた。"""

    @staticmethod
    def _doc(mocker, pages):
        mock_pages = []
        for text in pages:
            page = mocker.MagicMock()
            page.get_text.return_value = text
            mock_pages.append(page)
        doc = mocker.MagicMock()
        doc.__iter__ = mocker.Mock(return_value=iter(mock_pages))
        doc.__enter__ = mocker.Mock(return_value=doc)
        doc.__exit__ = mocker.Mock(return_value=False)
        return doc, mock_pages

    def test_it_downloads_through_the_guarded_downloader(self, mocker):
        dl = mocker.patch("doc_ingest.ingest.arxiv.safe_download")
        doc, _ = self._doc(mocker, ["abstract page"])
        mocker.patch("doc_ingest.core.pdf_text.pymupdf.open", return_value=doc)
        from doc_ingest.ingest.arxiv import _fetch_pdf_text

        assert _fetch_pdf_text("1706.03762") == "abstract page"
        assert dl.call_args.args[0] == "https://arxiv.org/pdf/1706.03762"

    def test_it_stops_reading_pages_once_enough_text_is_collected(self, mocker):
        mocker.patch("doc_ingest.ingest.arxiv.safe_download")
        doc, pages = self._doc(mocker, ["x" * 5000] * 200)
        mocker.patch("doc_ingest.core.pdf_text.pymupdf.open", return_value=doc)
        from doc_ingest.ingest.arxiv import _fetch_pdf_text

        out = _fetch_pdf_text("1706.03762")
        assert len(out) == 8000
        read = sum(1 for p in pages if p.get_text.called)
        assert read <= 3, f"{read} ページ読んだ (8000 字に届いた時点で止めるはず)"

    def test_an_oversized_pdf_falls_back_to_the_abstract(self, mocker, caplog):
        import logging

        from doc_ingest.core.url_guard import UnsafeURLError

        mocker.patch(
            "doc_ingest.ingest.arxiv.safe_download", side_effect=UnsafeURLError("response exceeds")
        )
        from doc_ingest.ingest.arxiv import _fetch_pdf_text

        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.arxiv"):
            assert _fetch_pdf_text("1706.03762") == ""
        assert "PDF fetch failed" in caplog.text

    def test_the_api_request_goes_through_safe_get(self, mocker):
        sg = mocker.patch(
            "doc_ingest.ingest.arxiv.safe_get",
            return_value=httpx.Response(
                200, text=ARXIV_API_RESPONSE, request=httpx.Request("GET", "https://x")
            ),
        )
        from doc_ingest.ingest.arxiv import _fetch_arxiv

        assert _fetch_arxiv("1706.03762")["title"]
        assert sg.call_args.args[0] == "https://export.arxiv.org/api/query?id_list=1706.03762"


class TestBlogBodyLimit:
    def test_an_oversized_blog_page_is_refused_not_summarised(self, mocker):
        import socket

        from doc_ingest.core.url_guard import UnsafeURLError

        mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("93.184.216.34", 0))],
        )
        mocker.patch(
            "doc_ingest.ingest.arxiv.safe_get",
            side_effect=UnsafeURLError("response exceeds 52428800 bytes"),
        )
        distill = mocker.patch("doc_ingest.ingest.arxiv.distill_webpage")
        up = mocker.patch("doc_ingest.ingest.arxiv.upsert")
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(UnsafeURLError, match="exceeds"):
            ingest_arxiv("https://example.com/huge")
        distill.assert_not_called()
        up.assert_not_called()


def _atom(*inner: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry>' + "".join(inner) + "</entry></feed>"
    )


class TestFetchArxivMissingFields:
    """#450: 欠落要素は空文字・空リストになる挙動を固定する。"""

    @pytest.mark.parametrize(
        ("xml", "key", "expected"),
        [
            (_atom("<title>T</title><published>2020-01-02T00:00:00Z</published>"), "abstract", ""),
            (_atom("<title>T</title><summary>   </summary>"), "abstract", ""),
            (_atom("<summary>S</summary>"), "title", ""),
            (_atom("<summary>S</summary>"), "authors", []),
            (_atom("<summary>S</summary><author><name></name></author>"), "authors", []),
            (_atom("<summary>S</summary><author></author>"), "authors", []),
            (_atom("<summary>S</summary>"), "published_date", ""),
            (_atom("<summary>S</summary><published></published>"), "published_date", ""),
        ],
    )
    @respx.mock
    def test_missing_element_gives_empty_value(self, xml, key, expected):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=xml)
        )
        from doc_ingest.ingest.arxiv import _fetch_arxiv

        assert _fetch_arxiv("1706.03762")[key] == expected


class TestEmptyInputIsNotSummarised:
    """#450: 抄録も本文も空なら LLM に渡さず、空の要約を external point にしない。"""

    @pytest.fixture(autouse=True)
    def _hermetic(self, mocker):
        import socket

        mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("93.184.216.34", 0))],
        )
        self.paper = mocker.patch("doc_ingest.ingest.arxiv.distill_paper", return_value="distilled")
        self.web = mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="distilled")
        self.upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")
        with respx.mock:
            yield

    @pytest.mark.parametrize("summary", ["", "<summary>  </summary>"])
    def test_arxiv_with_empty_abstract_and_no_pdf_text_is_refused(self, mocker, summary):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=_atom("<title>T</title>", summary))
        )
        mocker.patch("doc_ingest.ingest.arxiv._fetch_pdf_text", return_value="  \n")
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(ValueError, match="1706.03762"):
            ingest_arxiv("https://arxiv.org/abs/1706.03762")
        self.paper.assert_not_called()
        self.upsert.assert_not_called()

    def test_arxiv_with_empty_abstract_but_pdf_text_is_still_ingested(self, mocker):
        respx.get("https://export.arxiv.org/api/query?id_list=1706.03762").mock(
            return_value=httpx.Response(200, text=_atom("<title>T</title>"))
        )
        mocker.patch("doc_ingest.ingest.arxiv._fetch_pdf_text", return_value="body text")
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://arxiv.org/abs/1706.03762")
        self.paper.assert_called_once()
        self.upsert.assert_called_once()

    @pytest.mark.parametrize("body", ["", "  \n\t "])
    def test_blog_empty_200_response_is_refused(self, body):
        respx.get("https://example.com/blog/post?sig=SECRET").mock(
            return_value=httpx.Response(200, text=body, headers={"content-type": "text/plain"})
        )
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(ValueError, match="本文が空") as ei:
            ingest_arxiv("https://example.com/blog/post?sig=SECRET")
        assert "SECRET" not in str(ei.value)
        self.web.assert_not_called()
        self.upsert.assert_not_called()

    def test_blog_204_is_refused(self):
        respx.get("https://example.com/blog/post").mock(return_value=httpx.Response(204))
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(ValueError, match="本文が空"):
            ingest_arxiv("https://example.com/blog/post")
        self.web.assert_not_called()
        self.upsert.assert_not_called()

    @pytest.mark.parametrize(
        "ctype", ["application/pdf", "image/png", "application/octet-stream", "application/zip"]
    )
    def test_blog_binary_content_type_is_refused(self, ctype):
        respx.get("https://example.com/blog/file?sig=SECRET").mock(
            return_value=httpx.Response(
                200, content=b"%PDF-1.4 \xff\xfe", headers={"content-type": ctype}
            )
        )
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(ValueError, match="テキストではない") as ei:
            ingest_arxiv("https://example.com/blog/file?sig=SECRET")
        assert "SECRET" not in str(ei.value)
        self.web.assert_not_called()
        self.upsert.assert_not_called()

    @pytest.mark.parametrize("ctype", ["application/yaml", "application/x-yaml; charset=utf-8"])
    def test_blog_yaml_content_types_pass(self, ctype):
        respx.get("https://example.com/spec.yaml").mock(
            return_value=httpx.Response(200, text="openapi: 3.0.0", headers={"content-type": ctype})
        )
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/spec.yaml")
        self.upsert.assert_called_once()

    @pytest.mark.parametrize(
        "ctype", ["application/pdf", "image/png", "application/zip", "application/javascript"]
    )
    def test_blog_binary_types_stay_refused_even_with_utf8_body(self, ctype):
        respx.get("https://example.com/docs/file").mock(
            return_value=httpx.Response(200, text="plain ascii", headers={"content-type": ctype})
        )
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(ValueError, match="テキストではない"):
            ingest_arxiv("https://example.com/docs/file")
        self.upsert.assert_not_called()

    def test_blog_error_message_hides_userinfo_and_query(self):
        url = "https://user:SECRET@example.com/blog/file?sig=SECRET"
        respx.get("https://example.com/blog/file?sig=SECRET").mock(
            return_value=httpx.Response(
                200, content=b"\x00\x01", headers={"content-type": "application/octet-stream"}
            )
        )
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(ValueError, match="テキストではない") as ei:
            ingest_arxiv(url)
        assert "SECRET" not in str(ei.value)
        assert "user" not in str(ei.value)
        self.upsert.assert_not_called()

    @pytest.mark.parametrize(
        "ctype",
        ["text/plain", "text/markdown; charset=utf-8", "application/json", "application/xml"],
    )
    def test_blog_text_like_content_types_still_pass(self, ctype):
        respx.get("https://example.com/blog/post").mock(
            return_value=httpx.Response(200, text="hello", headers={"content-type": ctype})
        )
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/blog/post")
        self.upsert.assert_called_once()


class TestBlogOctetStream:
    """#459/#469: application/octet-stream は本文が UTF-8 のテキストのときだけ通す。"""

    @pytest.fixture(autouse=True)
    def _hermetic(self, mocker):
        import socket

        mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("93.184.216.34", 0))],
        )
        self.web = mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="distilled")
        self.upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")
        with respx.mock:
            yield

    def _get(self, content, ctype):
        respx.get("https://example.com/docs/page").mock(
            return_value=httpx.Response(200, content=content, headers={"content-type": ctype})
        )
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/docs/page")

    @pytest.mark.parametrize(
        "ctype",
        [
            "application/octet-stream",
            "Application/Octet-Stream",
            "  application/octet-stream  ",
            "application/octet-stream; charset=utf-8",
        ],
    )
    def test_utf8_text_passes(self, ctype):
        self._get("# 日本語のドキュメント".encode(), ctype)
        self.web.assert_called_once()
        self.upsert.assert_called_once()

    def test_charset_is_ignored_and_body_is_decoded_as_utf8(self):
        self._get("# 日本語のドキュメント".encode(), "application/octet-stream; charset=shift_jis")
        assert self.web.call_args.args[0] == "# 日本語のドキュメント"

    @pytest.mark.parametrize(
        "ctype",
        [
            "application/octet-stream",
            "APPLICATION/OCTET-STREAM",
            " application/octet-stream ",
            "application/octet-stream; charset=utf-8",
        ],
    )
    @pytest.mark.parametrize(
        "content", [b"%PDF-1.4 \xff\xfe", b"text\x00more", b"\xe3\x81", b"%PDF-1.4 ascii only"]
    )
    def test_binary_or_pdf_body_is_refused(self, ctype, content):
        with pytest.raises(ValueError, match="テキストではない"):
            self._get(content, ctype)
        self.web.assert_not_called()
        self.upsert.assert_not_called()

    def test_is_textual_requires_content(self):
        from doc_ingest.ingest.arxiv import _is_textual

        with pytest.raises(TypeError):
            _is_textual("application/octet-stream")


class TestHardening317:
    @pytest.mark.parametrize(
        "url",
        [
            "https://evil.example/?u=arxiv.org/abs/1706.03762",
            "https://evil.example/arxiv.org/abs/1706.03762",
            "https://notarxiv.org/abs/1706.03762",
            "https://arxiv.org.evil.example/abs/1706.03762",
        ],
    )
    def test_other_hosts_do_not_match(self, url):
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id(url) is None

    @pytest.mark.parametrize("host", ["arxiv.org", "www.arxiv.org", "export.arxiv.org"])
    def test_arxiv_hosts_match(self, host):
        from doc_ingest.ingest.arxiv import _arxiv_id

        assert _arxiv_id(f"https://{host}/abs/1706.03762v2?x=1") == "1706.03762"

    def test_blog_url_query_is_not_stored_in_source_url(self, mocker):
        mocker.patch("doc_ingest.ingest.arxiv.assert_safe_url")
        resp = mocker.Mock(text="plain body", headers={"content-type": "text/plain"})
        mocker.patch("doc_ingest.ingest.arxiv.safe_get", return_value=resp)
        mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="d")
        upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")

        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/post?sig=SECRET#x")

        assert upsert.call_args[0][1][0]["source_url"] == "https://example.com/post"


class TestBlogPrivateUrlIsLocalOnly:
    """#468: query / userinfo 付きのブログ URL は非公開扱い。Anthropic に送らない。"""

    @pytest.fixture(autouse=True)
    def _hermetic(self, mocker):
        mocker.patch("doc_ingest.ingest.arxiv.assert_safe_url")
        resp = mocker.Mock(text="plain body", headers={"content-type": "text/plain"})
        resp.content = b"plain body"
        mocker.patch("doc_ingest.ingest.arxiv.safe_get", return_value=resp)
        self.web = mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="d")
        mocker.patch("doc_ingest.ingest.arxiv.upsert")

    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/post?sig=SECRET",
            "https://user:pw@example.com/post",
            "https://example.com/post?sig=SECRET#frag",
        ],
    )
    def test_signed_or_credentialed_blog_url_is_local_only(self, url):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv(url)
        assert self.web.call_args.kwargs["local_only"] is True

    def test_plain_blog_url_may_use_anthropic(self):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/post#frag")
        assert self.web.call_args.kwargs["local_only"] is False

    def test_allow_cloud_opts_a_signed_blog_url_in(self):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/post?sig=SECRET", allow_cloud=True)
        assert self.web.call_args.kwargs["local_only"] is False


class TestBlogRedirectToSignedUrl:
    """#481: 素の URL が署名付き URL へリダイレクトしたら、本文は非公開扱い。"""

    SIGNED = "https://bucket.example/doc?X-Amz-Signature=SECRET"

    @pytest.fixture(autouse=True)
    def _hermetic(self, mocker):
        mocker.patch("doc_ingest.ingest.arxiv.assert_safe_url")
        resp = mocker.Mock(text="plain body", headers={"content-type": "text/plain"})
        resp.content = b"plain body"

        def fake_get(url, *, hops=None, **kw):
            if hops is not None:
                hops.append(self.SIGNED)
            return resp

        mocker.patch("doc_ingest.ingest.arxiv.safe_get", side_effect=fake_get)
        self.web = mocker.patch("doc_ingest.ingest.arxiv.distill_webpage", return_value="d")
        mocker.patch("doc_ingest.ingest.arxiv.upsert")

    def test_redirect_to_signed_url_is_local_only(self):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/post")
        assert self.web.call_args.kwargs["local_only"] is True

    def test_allow_cloud_opts_in(self):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        ingest_arxiv("https://example.com/post", allow_cloud=True)
        assert self.web.call_args.kwargs["local_only"] is False


def test_signed_blog_url_never_calls_anthropic_when_local_llm_fails(mocker):
    """署名付き URL でローカル LLM が失敗しても Anthropic を呼ばず DistillError になる。"""
    from doc_ingest.core import distiller
    from doc_ingest.ingest.arxiv import ingest_arxiv
    from tests.conftest import override_settings

    mocker.patch("doc_ingest.ingest.arxiv.assert_safe_url")
    resp = mocker.Mock(text="plain body", headers={"content-type": "text/plain"})
    resp.content = b"plain body"
    mocker.patch("doc_ingest.ingest.arxiv.safe_get", return_value=resp)
    upsert = mocker.patch("doc_ingest.ingest.arxiv.upsert")
    mocker.patch("urllib.request.urlopen", side_effect=OSError("refused"))
    override_settings(anthropic_api_key="sk-fake")
    anth = mocker.patch.object(distiller, "_anthropic", return_value="LEAKED")

    with pytest.raises(distiller.DistillError):
        ingest_arxiv("https://example.com/post?sig=SECRET")
    anth.assert_not_called()
    upsert.assert_not_called()
