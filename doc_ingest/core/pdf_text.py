"""PDF からテキストを取り出す共通処理 (doc_ingest/ingest/pdf.py と doc_ingest/ingest/arxiv.py が使う)。"""

from pathlib import Path

import pymupdf


def extract_pdf_text(source: Path | bytes, limit: int | None = None) -> str:
    """ページ本文を ``\\n\\n`` で結合して返す。

    ``source`` が Path ならファイルから、bytes ならメモリ上のストリームから開く。
    ``limit`` を渡すと、その文字数に届いた時点でページ読みを止め、``limit`` 文字に切り詰める。
    例外時も含め、document は必ず close される。
    """
    try:
        if isinstance(source, bytes):
            doc = pymupdf.open(stream=source, filetype="pdf")
        else:
            doc = pymupdf.open(str(source), filetype="pdf")
    except (RuntimeError, OSError) as e:
        # 破損・空・PDF でないファイル・ディレクトリ (pymupdf.FileDataError 系は RuntimeError)
        # 呼び出し側 (cli.py) は ValueError を 1 行のエラーにする。FileNotFoundError は別扱いで通す
        if isinstance(e, FileNotFoundError | PermissionError):
            raise
        reason = " ".join(str(e).split()) or type(e).__name__
        raise ValueError(f"PDF を開けません: {reason}") from e
    pages: list[str] = []
    n = 0
    with doc:
        try:
            for page in doc:
                pages.append(page.get_text())
                n += len(pages[-1]) + 2
                if limit is not None and n >= limit:
                    break
        except (ValueError, RuntimeError) as e:
            # 暗号化 PDF は ValueError ("document closed or encrypted")、壊れたページは RuntimeError
            reason = " ".join(str(e).split()) or type(e).__name__
            raise ValueError(f"PDF を開けません: {reason}") from e
    text = "\n\n".join(pages)
    return text if limit is None else text[:limit]
