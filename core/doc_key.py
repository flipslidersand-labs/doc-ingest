"""Stable identity for an ingested document: ``<repo>/<path-in-repo>`` (#216).

The post-commit hook runs in each repo's root and sees *relative* paths (``CLAUDE.md``),
while a manual run sees *absolute* paths. Keying points by the bare path made two repos'
``CLAUDE.md`` collide (same point id; the stale-id sweep then deleted the other repo's
chunks) and made hook/manual runs of the same file produce different ids.

``repo`` is the main working tree's directory name (``git rev-parse --git-common-dir``'s
parent), so a linked worktree resolves to the same repo as the main checkout.
Files outside any git repo fall back to their absolute path (repo = "").
"""

import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple


class DocKey(NamedTuple):
    repo: str
    key: str


def _git(cwd: Path, *args: str) -> str | None:
    # フック内で git が設定する GIT_DIR 等を引き継ぐと -C が無視され、別リポを見てしまう (#314)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False, env=env
    )
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


@lru_cache(maxsize=256)
def _repo_info(directory: Path) -> tuple[Path, str] | None:
    """(worktree toplevel, main repo name) for *directory*, or None outside a git repo."""
    top = _git(directory, "rev-parse", "--show-toplevel")
    if top is None:
        return None
    common = _git(directory, "rev-parse", "--path-format=absolute", "--git-common-dir")
    main_dir = Path(common).parent if common and Path(common).name == ".git" else Path(top)
    return Path(top).resolve(), main_dir.name


REPO_ID_LEN = 12


def repo_root_id(path: str | Path) -> str | None:
    """Repo identity that survives directory renames: first 12 hex of the root commit SHA (#410).

    Several root commits → the smallest SHA. None when git cannot say: outside a repo, no commit
    yet, or a shallow clone (its "root" is only the cut-off point and differs per clone).
    """
    d = Path(path)
    if not d.is_dir():
        d = _nearest_existing_dir(d)
    if _git(d, "rev-parse", "--is-shallow-repository") != "false":
        return None
    roots = _git(d, "rev-list", "--max-parents=0", "HEAD")
    return min(roots.split())[:REPO_ID_LEN] if roots else None


def _nearest_existing_dir(path: Path) -> Path:
    for p in (path.parent, *path.parent.parents):
        if p.is_dir():
            return p
    return Path.cwd()


def doc_key(path: str | Path) -> DocKey:
    """Return the identity of *path* (it need not exist, e.g. a file deleted in the commit)."""
    resolved = Path(path).resolve()
    info = _repo_info(_nearest_existing_dir(resolved))
    if info is not None:
        top, repo = info
        try:
            return DocKey(repo, f"{repo}/{resolved.relative_to(top).as_posix()}")
        except ValueError:
            pass  # the file resolves outside the repo (symlink) → absolute fallback
    return DocKey("", str(resolved))


class DocIdentity(NamedTuple):
    """``repo_id`` / ``rel`` are None when the file has no usable repo identity (#410)."""

    repo: str
    key: str
    repo_id: str | None
    rel: str | None


def doc_identity(path: str | Path, *, lexical: bool = False) -> DocIdentity:
    """``doc_key`` (or ``lexical_doc_key``) plus the rename-proof id and in-repo relative path.

    Points are identified by ``repo_id`` + ``rel`` so that renaming the checkout directory does
    not orphan them. Without a ``repo_id`` (outside git, no commit, shallow) both are None and
    callers fall back to the ``key``-based id.
    """
    dk = lexical_doc_key(path) if lexical else doc_key(path)
    if not dk.repo:
        return DocIdentity(dk.repo, dk.key, None, None)
    repo_id = repo_root_id(Path(os.path.abspath(path)) if lexical else Path(path).resolve())
    if repo_id is None:
        return DocIdentity(dk.repo, dk.key, None, None)
    return DocIdentity(dk.repo, dk.key, repo_id, dk.key[len(dk.repo) + 1 :])


def escapes_repo(path: str | Path) -> bool:
    """True if *path* sits inside a git repo but resolves, through symlinks, to somewhere outside it.

    The repo root is found by walking up the *lexical* path to the nearest directory holding a
    ``.git`` (file or dir), without following symlinks. Using ``git rev-parse`` from the path's
    resolved location would miss ``docs -> ~/.ssh``: the resolved parent is not in the repo at all.
    A path outside every git repo cannot "escape" one, so it is not flagged here.
    """
    lexical = Path(os.path.abspath(path))
    top = next((p for p in lexical.parents if os.path.lexists(p / ".git")), None)
    if top is None:
        return False
    try:
        # realpath は raw (``..`` 未正規化) を前から辿る。OS と同じく symlink 解決後に ``..`` を処理するので、
        # ``link/../x`` (link がリポ外を指す) の実体を正しく判定できる。
        Path(os.path.realpath(os.path.join(os.getcwd(), os.fspath(path)))).relative_to(
            top.resolve()
        )
    except ValueError:
        return True
    return False


def lexical_doc_key(path: str | Path) -> DocKey:
    """symlink を辿らずに数えた *path* 自身の identity (#296)。

    symlink 自身の point を消すときに使う。``doc_key`` は解決後のパス (= リンク先) で key を作るので、
    リポ内の別文書を指す symlink を消すと、その文書の point まで消えてしまう。
    リポの検出は ``escapes_repo`` と同じく字面のパスで ``.git`` を探す。見つからなければ ``doc_key``。
    """
    lexical = Path(os.path.abspath(path))
    top = next((p for p in lexical.parents if os.path.lexists(p / ".git")), None)
    info = _repo_info(top) if top is not None else None
    if info is None:
        return doc_key(path)
    _, repo = info
    return DocKey(repo, f"{repo}/{lexical.relative_to(top).as_posix()}")
