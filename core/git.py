"""Git utilities shared across ingest modules."""

import logging
import os
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

_log = logging.getLogger(__name__)

# Variables that make git operate on a repo other than the one ``-C`` names.
_REPO_SELECTING_ENV = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_NAMESPACE",
        "GIT_PREFIX",
        "GIT_QUARANTINE_PATH",
    }
)


def run_git(cwd: str | Path, *args: str) -> subprocess.CompletedProcess[str]:
    """``git -C cwd *args`` with the repo-selecting ``GIT_*`` variables dropped.

    Inside a hook git sets GIT_DIR etc., which would make ``-C`` be ignored and point at
    another repo (#314). Only those variables are dropped (``_REPO_SELECTING_ENV``);
    ``GIT_CONFIG_COUNT``/``GIT_CONFIG_KEY_*``/``GIT_CONFIG_PARAMETERS`` are kept because
    containers pass ``safe.directory`` that way, and without it git fails with "dubious
    ownership" and nothing is ingested (#509). They are not repo-selecting variables like
    GIT_DIR, but a setting such as ``core.worktree`` passed this way could still change the
    working tree.
    """
    env = {k: v for k, v in os.environ.items() if k not in _REPO_SELECTING_ENV}
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False, env=env
    )


def lexical_repo_tops(lexical: Path) -> Iterator[Path]:
    """Ancestors of the absolute *lexical* path holding a ``.git`` (file or dir), nearest first.

    Purely lexical: symlinks are not followed (``lexists``, so a worktree's ``.git`` file counts).
    """
    return (p for p in lexical.parents if os.path.lexists(p / ".git"))


def changed_files(repo_path: str | Path = ".") -> list[Path]:
    """Return files changed in the last commit (HEAD~1 vs HEAD, ignoring the working tree) — including deleted ones and renamed-away paths.

    The paths are relative to the **repository root**, whatever the cwd is (``git diff
    --name-only`` without ``--relative``). Filter on them as such; to open them use
    :func:`resolve_from_cwd` — from a subdirectory the bare paths name nothing (#354).

    Returns an empty list when ``git diff HEAD~1 HEAD`` fails (e.g. initial commit,
    shallow clone).  Callers must not treat the return value as "all tracked
    files" in the error case, so we no longer fall back to ``git ls-files``.

    * ``-z``: NUL-separated and never quoted. Without it git prints non-ASCII paths as
      ``"10-projects/\\346\\227…md"`` (``core.quotepath``), which names no file — Japanese
      notes were silently skipped.
    * ``--no-renames``: a rename is reported as delete(old) + add(new). By default only the new
      path is listed, so the old path's points could never be removed (#217).
    """
    r = run_git(repo_path, "diff", "--name-only", "-z", "--no-renames", "HEAD~1", "HEAD")
    if r.returncode != 0:
        _log.warning(
            "git diff HEAD~1 HEAD failed (returncode=%d, stderr=%r); "
            "returning empty list to avoid full-repo ingest",
            r.returncode,
            r.stderr.strip(),
        )
        return []
    return [Path(p) for p in r.stdout.split("\0") if p]


def repo_root(repo_path: str | Path = ".") -> Path | None:
    """The working-tree root of the repo containing *repo_path*, or None if git can't tell."""
    r = run_git(repo_path, "rev-parse", "--show-toplevel")
    top = r.stdout.strip()
    return Path(top).resolve() if r.returncode == 0 and top else None


def resolve_from_cwd(paths: Iterable[Path], repo_path: str | Path = ".") -> list[Path]:
    """Turn repo-root-relative *paths* (from :func:`changed_files`) into paths usable from the cwd.

    At the repo root (the post-commit hook) they are returned unchanged. From a subdirectory they
    become absolute, so a file that exists is found and a deleted one is still missing. If the
    root can't be determined, returns an empty list: guessing "relative to the cwd" would make
    every existing file look deleted and its points get removed (#354).
    """
    paths = list(paths)
    root = repo_root(repo_path)
    if root is None:
        _log.warning(
            "could not determine the git repo root; skipping %d changed path(s)", len(paths)
        )
        return []
    if str(repo_path) == "." and root == Path.cwd().resolve():
        return paths
    return [root / p for p in paths]


def head_sha(repo_path: str | Path = ".") -> str:
    """Return the short SHA of HEAD, or empty string on error."""
    r = run_git(repo_path, "rev-parse", "--short", "HEAD")
    if r.returncode != 0:
        _log.warning(
            "git rev-parse --short HEAD failed (returncode=%d, stderr=%r)",
            r.returncode,
            r.stderr.strip(),
        )
        return ""
    return r.stdout.strip()
