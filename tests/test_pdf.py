"""Tests for doc_ingest/ingest/pdf.py"""

import httpx
import pytest
import respx

from tests.conftest import override_settings

FAKE_TEXT = "Introduction\n\n" + "word " * 200


class TestExtractTextFromPath:
    """pymupdf でページを読み、`\n\n` で結合する (#227: 呼び出し元の無い bytes 版 extract_text は削除)。"""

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
        doc.__exit__ = mocker.Mock(return_value=False)  # 実物の Document は __exit__ で close する
        return doc

    def test_single_page(self, mocker, tmp_path):
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF-fake")
        mocker.patch("pymupdf.open", return_value=self._doc(mocker, ["page one text"]))

        from doc_ingest.ingest.pdf import _extract_text_from_path

        assert _extract_text_from_path(pdf) == "page one text"

    def test_multipage_joined_with_double_newline(self, mocker, tmp_path):
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF-fake")
        mocker.patch("pymupdf.open", return_value=self._doc(mocker, ["page one", "page two"]))

        from doc_ingest.ingest.pdf import _extract_text_from_path

        assert _extract_text_from_path(pdf) == "page one\n\npage two"

    def test_the_document_is_closed(self, mocker, tmp_path):
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF-fake")
        doc = self._doc(mocker, ["x"])
        mocker.patch("pymupdf.open", return_value=doc)

        from doc_ingest.ingest.pdf import _extract_text_from_path

        _extract_text_from_path(pdf)
        doc.__exit__.assert_called_once()

    def test_missing_file_raises_before_opening(self, mocker, tmp_path):
        opener = mocker.patch("pymupdf.open")

        from doc_ingest.ingest.pdf import _extract_text_from_path

        with pytest.raises(FileNotFoundError):
            _extract_text_from_path(tmp_path / "nope.pdf")
        opener.assert_not_called()


class TestIngestPdf:
    def test_local_file_not_found_raises(self):
        from doc_ingest.ingest.pdf import ingest_pdf

        with pytest.raises(FileNotFoundError):
            ingest_pdf("/nonexistent/path/file.pdf")

    def test_empty_pdf_skips_upsert(self, mocker, tmp_path, caplog):
        pdf = tmp_path / "empty.pdf"
        pdf.write_bytes(b"%PDF-fake")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value="   ")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        import logging

        from doc_ingest.ingest.pdf import ingest_pdf

        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.pdf"):
            ingest_pdf(str(pdf))

        mock_upsert.assert_not_called()
        assert "no text extracted" in caplog.text

    def test_local_pdf_upserted(self, mocker, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-fake")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT)
        mocker.patch(
            "doc_ingest.ingest.pdf.distill_text", side_effect=lambda text, purpose, **kw: text
        )
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(str(pdf), tags=["research"])

        mock_upsert.assert_called_once()
        points = mock_upsert.call_args[0][1]
        assert len(points) > 0
        assert points[0]["source"] == "pdf"
        assert points[0]["trust"] == "external"
        assert points[0]["tags"] == ["research"]

    def test_distill_failure_keeps_old_chunks(self, mocker, tmp_path):
        """要約が全バックエンド失敗で例外になっても、旧チャンクを先に消してはいけない。"""
        from doc_ingest.core.distiller import DistillError

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-fake")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT)
        mocker.patch("doc_ingest.ingest.pdf.distill_text", side_effect=DistillError("down"))
        mock_delete = mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.pdf import ingest_pdf

        with pytest.raises(DistillError):
            ingest_pdf(str(pdf))

        mock_delete.assert_not_called()
        mock_upsert.assert_not_called()

    @pytest.fixture
    def public_dns(self, mocker):
        import socket

        return mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("93.184.216.34", 0))],
        )

    @respx.mock
    def test_remote_url_fetches_and_upserts(self, mocker, public_dns):
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT)
        mocker.patch(
            "doc_ingest.ingest.pdf.distill_text", side_effect=lambda text, purpose, **kw: text
        )
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf")

        mock_upsert.assert_called_once()
        points = mock_upsert.call_args[0][1]
        assert points[0]["source_url"] == "https://example.com/paper.pdf"

    @respx.mock
    def test_remote_404_raises(self, mocker, public_dns):
        respx.get("https://example.com/missing.pdf").mock(return_value=httpx.Response(404))
        from doc_ingest.ingest.pdf import ingest_pdf

        with pytest.raises(httpx.HTTPStatusError):
            ingest_pdf("https://example.com/missing.pdf")

    def test_deterministic_chunk_ids(self, mocker, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-fake")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT)
        mocker.patch(
            "doc_ingest.ingest.pdf.distill_text", side_effect=lambda text, purpose, **kw: text
        )
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(str(pdf))
        ids1 = [p["id"] for p in mock_upsert.call_args[0][1]]

        mock_upsert.reset_mock()
        ingest_pdf(str(pdf))
        ids2 = [p["id"] for p in mock_upsert.call_args[0][1]]

        assert ids1 == ids2


class TestIngestPdfSafety:
    """#215: 旧チャンクの先行削除でデータを失わない / 非公開 PDF を Anthropic に送らない。"""

    def _patches(self, mocker, old_ids=()):
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT)
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=list(old_ids))
        order = mocker.Mock()
        mocker.patch("doc_ingest.core.qdrant.upsert", order.upsert)
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids", order.delete)
        return order

    def test_embedding_failure_keeps_old_chunks(self, mocker, tmp_path):
        """upsert (= embed) が落ちても、旧チャンクは 1 件も消えない。"""
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-fake")
        order = self._patches(mocker, old_ids=["old-1", "old-2"])
        mocker.patch(
            "doc_ingest.ingest.pdf.distill_text", side_effect=lambda text, purpose, **kw: text
        )
        order.upsert.side_effect = RuntimeError("embedding service down")

        from doc_ingest.ingest.pdf import ingest_pdf

        with pytest.raises(RuntimeError):
            ingest_pdf(str(pdf))

        order.delete.assert_not_called()

    def test_stale_chunks_are_deleted_only_after_a_successful_upsert(self, mocker, tmp_path):
        from doc_ingest.core.ids import make_id

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-fake")
        source_url = str(pdf.resolve())
        keep_id = make_id(f"{source_url}:0")
        order = self._patches(mocker, old_ids=[keep_id, "stale-id"])
        mocker.patch(
            "doc_ingest.ingest.pdf.distill_text", side_effect=lambda text, purpose, **kw: text
        )

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(str(pdf))

        assert [c[0] for c in order.mock_calls] == ["upsert", "delete"]
        assert order.delete.call_args.args == ("research", ["stale-id"])

    def test_local_pdf_is_summarised_locally_only_by_default(self, mocker, tmp_path):
        pdf = tmp_path / "private.pdf"
        pdf.write_bytes(b"%PDF-fake")
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(str(pdf))

        assert distill.call_count > 0
        assert all(c.kwargs["local_only"] is True for c in distill.call_args_list)

    def test_allow_cloud_opts_a_local_pdf_into_anthropic(self, mocker, tmp_path):
        pdf = tmp_path / "private.pdf"
        pdf.write_bytes(b"%PDF-fake")
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(str(pdf), allow_cloud=True)

        assert all(c.kwargs["local_only"] is False for c in distill.call_args_list)

    @respx.mock
    def test_remote_pdf_is_a_public_document_so_cloud_is_allowed(self, mocker):
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf")

        assert all(c.kwargs["local_only"] is False for c in distill.call_args_list)

    @respx.mock
    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/paper.pdf?token=SECRET",
            "https://user:pw@example.com/paper.pdf",
            "https://user@example.com/paper.pdf",
        ],
    )
    def test_signed_or_credentialed_url_is_private_so_local_only(self, mocker, url):
        respx.get(url.split("?")[0]).mock(return_value=httpx.Response(200, content=b"%PDF-fake"))
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(url)

        assert distill.call_count > 0
        assert all(c.kwargs["local_only"] is True for c in distill.call_args_list)

    @respx.mock
    def test_allow_cloud_opts_a_signed_url_into_anthropic(self, mocker):
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf?token=SECRET", allow_cloud=True)

        assert all(c.kwargs["local_only"] is False for c in distill.call_args_list)

    @pytest.fixture
    def redirect_dns(self, mocker):
        import socket

        return mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("93.184.216.34", 0))],
        )

    @respx.mock
    @pytest.mark.parametrize(
        "location",
        [
            "https://files.example.com/p.pdf?X-Amz-Signature=SECRET",
            "https://user:pw@files.example.com/p.pdf",
        ],
    )
    def test_redirect_to_signed_url_is_private_so_local_only(self, mocker, location, redirect_dns):
        """#424: 入力 URL に query が無くても、リダイレクト先が署名付きなら非公開扱い。"""
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(302, headers={"location": location})
        )
        respx.get(location.split("?")[0].replace("user:pw@", "")).mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf")

        assert distill.call_count > 0
        assert all(c.kwargs["local_only"] is True for c in distill.call_args_list)

    @respx.mock
    def test_redirect_to_signed_url_with_allow_cloud_may_use_anthropic(self, mocker, redirect_dns):
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(
                302, headers={"location": "https://files.example.com/p.pdf?X-Amz-Signature=S"}
            )
        )
        respx.get("https://files.example.com/p.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf", allow_cloud=True)

        assert all(c.kwargs["local_only"] is False for c in distill.call_args_list)

    @respx.mock
    def test_plain_signed_plain_redirect_chain_is_private(self, mocker, redirect_dns):
        """#424: 素 -> 署名付き -> 素 と辿っても、署名付きを経由したので非公開扱い。"""
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(
                302, headers={"location": "https://files.example.com/p.pdf?X-Amz-Signature=S"}
            )
        )
        respx.get("https://files.example.com/p.pdf").mock(
            return_value=httpx.Response(302, headers={"location": "https://cdn.example.com/f.pdf"})
        )
        respx.get("https://cdn.example.com/f.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf")

        assert distill.call_count > 0
        assert all(c.kwargs["local_only"] is True for c in distill.call_args_list)

    @respx.mock
    def test_redirect_to_plain_url_stays_public(self, mocker, redirect_dns):
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(302, headers={"location": "https://cdn.example.com/p.pdf"})
        )
        respx.get("https://cdn.example.com/p.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf")

        assert all(c.kwargs["local_only"] is False for c in distill.call_args_list)

    @respx.mock
    def test_fragment_only_url_stays_public(self, mocker):
        respx.get("https://example.com/paper.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-fake")
        )
        self._patches(mocker)
        distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/paper.pdf#page=3")

        assert all(c.kwargs["local_only"] is False for c in distill.call_args_list)


class TestIngestPdfUrlSafety:
    """#214: URL 入力は url_guard を通る (SSRF・リダイレクト・サイズ)。"""

    @pytest.fixture(autouse=True)
    def _no_real_network(self):
        """未登録のリクエストは接続せず即失敗させる。ガードが壊れても実ネットワークに出ない。"""
        with respx.mock:
            yield

    @pytest.fixture(autouse=True)
    def _no_side_effects(self, mocker):
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        self.upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.ingest.pdf.distill_text", return_value="d")
        self.extract = mocker.patch(
            "doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT
        )

    @pytest.mark.parametrize(
        "url",
        [
            "http://example.com/a.pdf",  # 平文 http
            "https://10.0.0.1/a.pdf",
            "https://169.254.169.254/latest/meta-data",
            "https://[::ffff:127.0.0.1]/a.pdf",
            "https://100.64.0.1/a.pdf",  # CGNAT
        ],
    )
    def test_unsafe_urls_are_rejected_without_a_request(self, url):
        from doc_ingest.core.url_guard import UnsafeURLError
        from doc_ingest.ingest.pdf import ingest_pdf

        with pytest.raises(UnsafeURLError):
            ingest_pdf(url)
        self.extract.assert_not_called()
        self.upsert.assert_not_called()

    def test_redirect_to_an_internal_host_is_not_followed(self, mocker):
        import socket

        from doc_ingest.core.url_guard import UnsafeURLError
        from doc_ingest.ingest.pdf import ingest_pdf

        mocker.patch(
            "socket.getaddrinfo",
            side_effect=lambda host, *a, **k: [
                (
                    socket.AF_INET,
                    None,
                    None,
                    None,
                    ("93.184.216.34" if host == "example.com" else host, 0),
                )
            ],
        )
        respx.get("https://example.com/r.pdf").mock(
            return_value=httpx.Response(302, headers={"location": "https://192.168.1.1/x.pdf"})
        )
        internal = respx.get("https://192.168.1.1/x.pdf").mock(return_value=httpx.Response(200))
        with pytest.raises(UnsafeURLError):
            ingest_pdf("https://example.com/r.pdf")
        assert not internal.called
        self.upsert.assert_not_called()

    def test_oversized_pdf_is_rejected_and_the_temp_file_is_removed(self, mocker):
        import glob
        import tempfile

        from doc_ingest.core.url_guard import UnsafeURLError
        from doc_ingest.ingest.pdf import ingest_pdf

        def too_big(url, fileobj, **kw):
            fileobj.write(b"x" * 10)
            raise UnsafeURLError("response exceeds limit")

        mocker.patch("doc_ingest.ingest.pdf.safe_download", side_effect=too_big)
        before = set(glob.glob(f"{tempfile.gettempdir()}/tmp*.pdf"))
        with pytest.raises(UnsafeURLError):
            ingest_pdf("https://example.com/huge.pdf")
        assert (
            set(glob.glob(f"{tempfile.gettempdir()}/tmp*.pdf")) == before
        )  # 一時ファイルが残らない
        self.upsert.assert_not_called()

    def test_local_paths_do_not_go_through_the_downloader(self, mocker, tmp_path):
        from doc_ingest.ingest.pdf import ingest_pdf

        dl = mocker.patch("doc_ingest.ingest.pdf.safe_download")
        pdf = tmp_path / "local.pdf"
        pdf.write_bytes(b"%PDF")
        ingest_pdf(str(pdf))
        dl.assert_not_called()


def test_pdf_chunks_over_the_cap_are_not_distilled(mocker, tmp_path):
    """チャンク数の上限を超える PDF は、超過分を LLM 要約に回さない (#224)。"""
    pdf = tmp_path / "long.pdf"
    pdf.write_bytes(b"%PDF-fake")
    text = "\n\n".join(f"paragraph {i} " + "word " * 250 for i in range(10))
    override_settings(max_chunks_per_doc=2)
    mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=text)
    distill = mocker.patch("doc_ingest.ingest.pdf.distill_text", side_effect=lambda t, p, **kw: t)
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
    mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

    from doc_ingest.ingest.pdf import ingest_pdf

    ingest_pdf(str(pdf))

    assert distill.call_count == 2
    assert len(mock_upsert.call_args[0][1]) == 2


class TestHardening317:
    def test_zero_chunks_keeps_existing_points(self, mocker, tmp_path, caplog):
        pdf = tmp_path / "scan.pdf"
        pdf.write_bytes(b"%PDF-fake")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value="text")
        mocker.patch("doc_ingest.ingest.pdf.cap_chunks", return_value=[])
        replace = mocker.patch("doc_ingest.ingest.pdf.replace_points")

        import logging

        from doc_ingest.ingest.pdf import ingest_pdf

        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.pdf"):
            ingest_pdf(str(pdf))

        replace.assert_not_called()
        assert "keeping existing points" in caplog.text

    def test_local_pdf_over_size_limit_is_skipped_unread(self, mocker, tmp_path):
        pdf = tmp_path / "big.pdf"
        pdf.write_bytes(b"%PDF-" + b"x" * 100)
        override_settings(max_local_bytes=10)
        extract = mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path")
        replace = mocker.patch("doc_ingest.ingest.pdf.replace_points")

        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf(str(pdf))

        extract.assert_not_called()
        replace.assert_not_called()

    def test_url_query_and_fragment_are_not_stored_or_logged(self, mocker, caplog):
        mocker.patch("doc_ingest.ingest.pdf.safe_download")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT)
        mocker.patch(
            "doc_ingest.ingest.pdf.distill_text", side_effect=lambda text, purpose, **kw: text
        )
        replace = mocker.patch("doc_ingest.ingest.pdf.replace_points")

        import logging

        from doc_ingest.ingest.pdf import ingest_pdf

        with caplog.at_level(logging.INFO, logger="doc_ingest.ingest.pdf"):
            ingest_pdf("https://example.com/p.pdf?token=SECRET#frag")

        args = replace.call_args[0]
        assert all(p["source_url"] == "https://example.com/p.pdf" for p in args[3])
        assert "SECRET" not in caplog.text

    def test_urls_differing_only_by_query_do_not_overwrite_each_other(self, mocker):
        mocker.patch("doc_ingest.ingest.pdf.safe_download")
        mocker.patch("doc_ingest.ingest.pdf._extract_text_from_path", return_value=FAKE_TEXT)
        mocker.patch(
            "doc_ingest.ingest.pdf.distill_text", side_effect=lambda text, purpose, **kw: text
        )
        store: dict[str, dict] = {}

        def fake_replace(collection, key, value, points, keep_extra_ids=()):
            new = {p["id"] for p in points}
            for i in [i for i, p in store.items() if p.get(key) == value and i not in new]:
                del store[i]
            store.update({p["id"]: p for p in points})

        mocker.patch("doc_ingest.ingest.pdf.replace_points", side_effect=fake_replace)

        from doc_ingest.core.ids import make_id
        from doc_ingest.ingest.pdf import ingest_pdf

        ingest_pdf("https://example.com/dl?id=1")
        first = set(store)
        ingest_pdf("https://example.com/dl?id=2")

        assert first <= set(store)
        assert len(store) == 2 * len(first)
        # id は元の (query 付き) URL から作る = 旧実装と同じ
        assert make_id("https://example.com/dl?id=1:0") in first
