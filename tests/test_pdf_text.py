"""Tests for doc_ingest/core/pdf_text.py"""

import pytest

from doc_ingest.core.pdf_text import extract_pdf_text


def _doc(mocker, pages, error_on=None):
    mock_pages = []
    for i, text in enumerate(pages):
        page = mocker.MagicMock()
        if i == error_on:
            page.get_text.side_effect = RuntimeError("boom")
        else:
            page.get_text.return_value = text
        mock_pages.append(page)
    doc = mocker.MagicMock()
    doc.__iter__ = mocker.Mock(return_value=iter(mock_pages))
    doc.__enter__ = mocker.Mock(return_value=doc)
    doc.__exit__ = mocker.Mock(return_value=False)
    return doc, mock_pages


def test_path_source_joins_pages(mocker, tmp_path):
    doc, _ = _doc(mocker, ["a", "b"])
    opener = mocker.patch("pymupdf.open", return_value=doc)
    assert extract_pdf_text(tmp_path / "x.pdf") == "a\n\nb"
    assert opener.call_args.args == (str(tmp_path / "x.pdf"),)


def test_bytes_source_opens_as_stream(mocker):
    doc, _ = _doc(mocker, ["a"])
    opener = mocker.patch("pymupdf.open", return_value=doc)
    assert extract_pdf_text(b"%PDF") == "a"
    assert opener.call_args.kwargs == {"stream": b"%PDF", "filetype": "pdf"}


def test_document_closed_when_get_text_raises(mocker):
    doc, _ = _doc(mocker, ["a", "b"], error_on=1)
    mocker.patch("pymupdf.open", return_value=doc)
    with pytest.raises(ValueError, match="PDF を開けません: boom") as ei:
        extract_pdf_text(b"%PDF")
    assert isinstance(ei.value.__cause__, RuntimeError)
    doc.__exit__.assert_called_once()


def test_limit_truncates_and_stops_reading(mocker):
    doc, pages = _doc(mocker, ["x" * 5000] * 50)
    mocker.patch("pymupdf.open", return_value=doc)
    out = extract_pdf_text(b"%PDF", limit=8000)
    assert len(out) == 8000
    assert sum(1 for p in pages if p.get_text.called) <= 3


def test_no_limit_reads_everything(mocker):
    doc, pages = _doc(mocker, ["x" * 5000] * 5)
    mocker.patch("pymupdf.open", return_value=doc)
    assert len(extract_pdf_text(b"%PDF")) == 5000 * 5 + 2 * 4
    assert all(p.get_text.called for p in pages)


# --- 実 pymupdf で壊れた・暗号化・空の PDF を開く (#519)。バイト列はテスト内で生成する ---

_ZERO_PAGE_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\n"
    b"trailer<</Root 1 0 R/Size 3>>\n%%EOF\n"
)


def _encrypted_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    return doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="ow"
    )  # gitleaks:allow


@pytest.mark.parametrize("data", [b"not a pdf at all", b""])
def test_broken_bytes_raise_value_error(data):
    with pytest.raises(ValueError, match="PDF を開けません"):
        extract_pdf_text(data)


def test_encrypted_pdf_raises_value_error():
    with pytest.raises(ValueError, match="PDF を開けません.*encrypted"):
        extract_pdf_text(_encrypted_pdf())


def test_directory_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="PDF を開けません"):
        extract_pdf_text(tmp_path)


def test_zero_page_pdf_returns_empty_text():
    # ページ 0 は失敗ではなく空文字 (呼び出し側が「本文なし」の警告だけ出す)
    assert extract_pdf_text(_ZERO_PAGE_PDF) == ""


def test_cli_zero_page_pdf_is_not_a_failure(tmp_path):
    from click.testing import CliRunner

    from doc_ingest import cli

    f = tmp_path / "x.pdf"
    f.write_bytes(_ZERO_PAGE_PDF)
    result = CliRunner().invoke(cli.main, ["pdf", str(f)])
    assert result.exit_code == 0
    assert result.exception is None


def test_cli_get_text_runtime_error_is_one_line_error(tmp_path, mocker):
    from click.testing import CliRunner

    from doc_ingest import cli

    doc, _ = _doc(mocker, ["a", "b"], error_on=1)
    mocker.patch("pymupdf.open", return_value=doc)
    f = tmp_path / "x.pdf"
    f.write_bytes(b"%PDF")
    result = CliRunner().invoke(cli.main, ["pdf", str(f)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "PDF を開けません" in result.output
    assert len(result.output.strip().splitlines()) == 1


@pytest.mark.parametrize(
    "data", [b"not a pdf at all", b"", _encrypted_pdf()], ids=lambda d: str(d[:6])
)
def test_cli_pdf_reports_one_line_error_without_traceback(tmp_path, data):
    from click.testing import CliRunner

    from doc_ingest import cli

    f = tmp_path / "x.pdf"
    f.write_bytes(data)
    result = CliRunner().invoke(cli.main, ["pdf", str(f)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "PDF を開けません" in result.output
    assert len(result.output.strip().splitlines()) == 1
