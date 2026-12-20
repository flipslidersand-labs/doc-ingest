"""Shared markdown ingest pipeline for `notes` / `design` collections.

Flow per file: fetch old ids → chunk → distill in parallel → upsert → delete stale ids.
Callers only decide which files to ingest and how to distill a chunk.
"""

import logging
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client.http.exceptions import UnexpectedResponse

from doc_ingest.core.chunker import cap_chunks, chunk_markdown
from doc_ingest.core.config import get_settings
from doc_ingest.core.distiller import DistillError
from doc_ingest.core.doc_key import doc_identity, escapes_repo
from doc_ingest.core.git import changed_files, head_sha, lexical_repo_tops, resolve_from_cwd
from doc_ingest.core.ids import make_id
from doc_ingest.core.path_guard import _allowed_base, assert_safe_path
from doc_ingest.core.qdrant import replace_points
from doc_ingest.core.redact import redact_urls

_log = logging.getLogger(__name__)

# git 管理外のファイルの repo。空にすると scripts/migrate_doc_keys.py が「未移行」と見分けられない。
NO_REPO = "-"


@dataclass(frozen=True)
class IngestResult:
    """Failures of one ingest run, counted separately (#350).

    files_failed: files that raised (not ingested). The CLI exits non-zero for these.
    chunks_skipped: chunks whose distillation failed; their old point is kept. Warning only.
    """

    files_failed: int = 0
    chunks_skipped: int = 0


def _distill_or_none(distill_fn: Callable[[str], str], text: str) -> str | None:
    try:
        return distill_fn(text)
    except DistillError as e:
        _log.warning("distill failed: %s", e)
        return None


def _ingest_one(
    path: Path,
    *,
    ex: ThreadPoolExecutor,
    collection: str,
    source_label: str,
    distill_fn: Callable[[str], str],
    git_sha: str,
    now: str,
) -> int:
    """Ingest one file. Returns the number of chunks skipped because distillation failed."""
    # 識別子は <repo>/<リポ内の相対パス>。フック(相対パス)と手動(絶対パス)で同じになり、
    # 別リポの同名ファイルとは衝突しない (#216)。
    ident = doc_identity(path)
    # リンク切れ symlink は exists() が偽。それでも symlink 自身の key で消さないと、元の key の
    # 旧チャンクが残る (#352)。escapes_repo は存在しないパスでも realpath で判定できる。
    unsafe = path.is_symlink() or escapes_repo(path)
    if unsafe:
        # symlink は文書ではなく「指す先のパス」を持つだけ。リポ外 (~/.ssh など) の中身を LLM と
        # Qdrant に入れない。親ディレクトリが symlink でリポ外へ出る場合も同様 (#224)。
        # key は解決後 (= リポ外の実パス) になりうるので、原因の symlink があるリポ内のパスを出す
        _log.warning("skipping %s: symlink or resolves outside the repo", path)
        # 消すのは symlink 自身の point だけ。解決後の key だとリンク先の別文書の point を消す (#296)
        ident = doc_identity(path, lexical=True)
    repo, key, repo_id, rel = ident
    scope = (repo_id, rel) if repo_id and rel else None
    if unsafe or not path.exists():
        # 削除・リネームされた、または文書として無効になったファイル: その識別子の point を消す (#217)
        replace_points(collection, "file_path", key, [], repo_scope=scope)
        _log.info("removed %s from %s", key, collection)
        return 0
    max_bytes = get_settings().max_local_bytes
    if path.stat().st_size > max_bytes:
        # 巨大ファイルは読み込む前に見送る。既存の point は消さない (一時的な肥大化でデータを失わない)
        _log.warning("skipping %s: larger than MAX_LOCAL_BYTES=%d", key, max_bytes)
        return 0
    chunks = cap_chunks(chunk_markdown(path.read_text()), key)
    distilled_list = list(ex.map(lambda c: _distill_or_none(distill_fn, c["text"]), chunks))

    # 要約に失敗したチャンクは埋め込まず、既存の point も消さない(一時障害でデータを失わない)
    # repo_id がある間の id は repo_id と相対パスで決まる (ディレクトリ名が変わっても同じ, #410)。
    # 移行前の旧 id の point も、失敗したチャンクなら残す。
    def new_id(i: int) -> str:
        return make_id(f"{repo_id}:{rel}:{i}" if scope else f"{key}:{i}")

    failed_ids = set()
    for c, d in zip(chunks, distilled_list):
        if d is None:
            failed_ids.add(new_id(c["chunk_index"]))
            failed_ids.add(make_id(f"{key}:{c['chunk_index']}"))
    n_failed = sum(1 for d in distilled_list if d is None)
    points = [
        {
            "id": new_id(chunk["chunk_index"]),
            "text": distilled,
            "source": source_label,
            "trust": "internal",
            "file_path": key,
            "repo": repo or NO_REPO,
            **({"repo_id": repo_id, "rel_path": rel} if scope else {}),
            "section": chunk["section"],
            "git_sha": git_sha,
            "ingested_at": now,
        }
        for chunk, distilled in zip(chunks, distilled_list)
        if distilled is not None
    ]
    replace_points(
        collection, "file_path", key, points, keep_extra_ids=failed_ids, repo_scope=scope
    )
    _log.info("ingested %s (%d chunks) → %s", key, len(points), collection)
    if n_failed:
        _log.warning("%s: distill failed for %d chunk(s), skipped", key, n_failed)
    return n_failed


def ingest_markdown_files(
    files: Iterable[Path],
    *,
    collection: str,
    source_label: str,
    distill_fn: Callable[[str], str],
    git_sha: str,
    now: str,
) -> IngestResult:
    """Files that raised are logged and counted so the remaining files are still ingested;
    chunks skipped because distillation failed are counted apart from them (#350)."""
    files_failed = 0
    chunks_skipped = 0
    with ThreadPoolExecutor(max_workers=get_settings().distill_workers) as ex:
        for path in files:
            try:
                chunks_skipped += _ingest_one(
                    path,
                    ex=ex,
                    collection=collection,
                    source_label=source_label,
                    distill_fn=distill_fn,
                    git_sha=git_sha,
                    now=now,
                )
            except Exception as e:  # noqa: BLE001
                files_failed += 1
                # str(UnexpectedResponse) は応答本文を含む。状態コードだけ出す (#449)。他は URL を伏せる
                if isinstance(e, UnexpectedResponse):
                    detail = f"HTTP {e.status_code} {e.reason_phrase or ''}".strip()
                else:
                    detail = redact_urls(e)
                _log.warning("failed to ingest %s: %s: %s", path, type(e).__name__, detail)
                _log.debug("traceback for %s", path, exc_info=True)
    return IngestResult(files_failed=files_failed, chunks_skipped=chunks_skipped)


def changed_matching(
    is_target: Callable[[Path], bool],
    *,
    is_removable: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """The files changed in the last commit for which *is_target* is true.

    *is_removable* additionally lets through paths that no longer exist (deleted or renamed
    away) when it is true for them, so their points are removed even if *is_target* now rejects
    the path (#428).
    """
    # 絞り込みはリポルート相対のまま行い、開けるパス (cwd 相対) にしてから返す (#354)
    rel = [p for p in changed_files() if is_target(p) or (is_removable and is_removable(p))]
    resolved = resolve_from_cwd(rel)
    # repo root 不明のとき resolved は空 (resolve_from_cwd) なので zip も空になる
    return [
        r for p, r in zip(rel, resolved, strict=False) if is_target(p) or not os.path.lexists(r)
    ]


# .md でも docs/ 配下でもない名前: is_target (notes・design) がすべて拒否する
_SYMLINKED = "<symlinked-directory>"


def _target_relative(file: str) -> Path:
    """*file* as the post-commit hook would name it: relative to its git repo root.

    Found lexically (like ``escapes_repo``). A ``.git`` seen only through a directory symlink
    belongs to another repo, so a real repo root further up wins over it; it is used only when
    there is no other. A repo root that is itself reached through a symlink is fine. Outside any
    repo, relative to the allowed base directory; failing that, unchanged.

    If a directory symlink lies below that root, the hook never names the path (the repo holds
    only the link), so a name no ``is_target`` accepts is returned instead (#462).
    """
    lexical = Path(os.path.abspath(file))
    top = None
    via_link = None
    for p in lexical_repo_tops(lexical):
        if not os.path.islink(p):
            top = p
            break
        via_link = via_link or p
    top = top or via_link
    for root in (top, _allowed_base()):
        if root is not None and lexical.is_relative_to(root):
            # root より下に directory symlink があれば、フックが挙げない (リポには symlink
            # 自体しか無い) パス。どの is_target も通らない値にする (#462)
            if any(
                os.path.islink(p) for p in lexical.parents if p != root and p.is_relative_to(root)
            ):
                return Path(_SYMLINKED)
            return lexical.relative_to(root)
    return Path(file)


def ingest_changed_or_file(
    file: str | None,
    *,
    is_target: Callable[[Path], bool],
    changed: Callable[[], list[Path]],
    collection: str,
    source_label: str,
    distill_fn: Callable[[str], str],
    nothing_msg: str,
) -> IngestResult:
    """Ingest *file* or, without it, what *changed* returns.

    *file* must pass ``assert_safe_path`` and the same *is_target* test as the changed files
    (#360). Otherwise ``--file`` would pull in scratch notes or non-markdown files the hook
    skips. A rejected file is logged and counted as one failed file (nothing is read or written).

    The entry point shared by the markdown collections (design, notes): they differ only in
    which files count (*changed*), the collection, the source label and the distiller.
    Returns the failure counts so the CLI can exit non-zero for failed files (#332, #350).
    """
    now = datetime.now(UTC).isoformat()
    if file:
        # 検証だけに使い、取り込みには元 (未解決) のパスを渡す。解決後のパスだと symlink 判定が
        # 効かず、指す先の中身が取り込まれる (#315)
        assert_safe_path(file)
        # ".." は字句的に畳むと OS が実際に辿る先 (symlink の親) とずれ、symlink 判定を迂回する
        # ので、畳まず拒否する (#473)
        if ".." in Path(file).parts:
            _log.warning("skipping %s: a path containing '..' is not accepted", file)
            return IngestResult(files_failed=1)
        if not is_target(_target_relative(file)):
            _log.warning("skipping %s: not a target of the %s collection", file, collection)
            return IngestResult(files_failed=1)
        p = Path(file)
        # 明示指定の不存在は削除とみなさず失敗にする。削除の追従はフック (changed) 経由だけ (#492)。
        # symlink・リポ外に解決されるパスは従来どおり symlink 自身の point を消す (#296, #352)
        if not p.exists() and not (p.is_symlink() or escapes_repo(p)):
            _log.warning("skipping %s: file does not exist (points are kept)", file)
            return IngestResult(files_failed=1)
        files = [p]
    else:
        files = changed()
    # --file は cwd 外のリポのファイルでありうる。そのファイルのあるリポの HEAD を記録する。
    # パス検証の前に走らせると base dir 外・symlink 先の未検証ディレクトリで git が動く (#509)
    sha = head_sha(Path(file).parent if file else ".")
    if not files:
        _log.debug(nothing_msg)
        return IngestResult()
    result = ingest_markdown_files(
        files,
        collection=collection,
        source_label=source_label,
        distill_fn=distill_fn,
        git_sha=sha,
        now=now,
    )
    if result.files_failed or result.chunks_skipped:
        _log.warning(
            "%d file(s) failed, %d chunk(s) skipped (distill failed) while ingesting into %s"
            " (see warnings above)",
            result.files_failed,
            result.chunks_skipped,
            collection,
        )
    return result
