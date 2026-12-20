"""#410 PR2: point id = make_id(f"{repo_id}:{rel}:{i}"). 偽 Qdrant で ingest と移行の併用を確かめる。"""

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client.models import Filter, IsEmptyCondition

from doc_ingest.core.chunker import chunk_markdown
from doc_ingest.core.distiller import DistillError
from doc_ingest.core.doc_key import _repo_info, repo_root_id
from doc_ingest.core.ids import make_id
from doc_ingest.core.ingest_pipeline import ingest_markdown_files

_spec = importlib.util.spec_from_file_location(
    "migrate_repo_id", Path(__file__).parent.parent / "scripts" / "migrate_repo_id.py"
)
mig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mig)

COL = "design"
TEXT = "## First\n" + "alpha " * 60 + "\n\n## Second\n" + "beta " * 60


def _matches(payload, cond):
    if isinstance(cond, Filter):
        ok = all(_matches(payload, c) for c in cond.must or [])
        if cond.should:
            ok = ok and any(_matches(payload, c) for c in cond.should)
        return ok
    if isinstance(cond, IsEmptyCondition):
        return not payload.get(cond.is_empty.key)
    return payload.get(cond.key) == cond.match.value


class FakeQdrant:
    """doc_ingest.core.qdrant と scripts/migrate_repo_id.py の両方が使う分だけのメモリ上の Qdrant。"""

    def __init__(self):
        self.cols = {COL: {}}

    def scroll(self, collection_name, limit, offset=None, scroll_filter=None, **_):
        items = [
            (i, v, p)
            for i, (v, p) in self.cols[collection_name].items()
            if scroll_filter is None or _matches(p, scroll_filter)
        ]
        start = offset or 0
        page = items[start : start + limit]
        recs = [SimpleNamespace(id=i, vector=v, payload=p) for i, v, p in page]
        return recs, (start + limit if start + limit < len(items) else None)

    def collection_exists(self, name):
        return name in self.cols

    def retrieve(self, collection_name, ids, **_):
        return [SimpleNamespace(id=i) for i in ids if i in self.cols[collection_name]]

    def upsert(self, collection_name, points):
        for p in points:
            self.cols[collection_name][p.id] = (p.vector, p.payload)

    def delete(self, collection_name, points_selector):
        for i in points_selector:
            del self.cols[collection_name][i]


@pytest.fixture
def qd(mocker):
    fake = FakeQdrant()
    mocker.patch("doc_ingest.core.qdrant.client", return_value=fake)
    mocker.patch("doc_ingest.core.qdrant._collection_exists", return_value=True)
    mocker.patch("doc_ingest.core.qdrant.embed", side_effect=lambda texts: [[0.5] for _ in texts])
    return fake


@pytest.fixture(autouse=True)
def _clear_cache():
    _repo_info.cache_clear()
    yield
    _repo_info.cache_clear()


def _git(cwd, *args):
    subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
        check=True,
        capture_output=True,
    )


def _repo(parent, name, seed="x"):
    root = parent / name
    (root / "docs").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "seed.txt").write_text(seed)
    (root / "docs" / "a.md").write_text(TEXT)
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "init")
    return root


def _ingest(path, distill=lambda t: f"D:{t[:6]}"):
    ingest_markdown_files(
        [path], collection=COL, source_label="s", distill_fn=distill, git_sha="sha", now="t"
    )


def _seed_legacy(qd, repo_dir_name, rel):
    """移行前のコードが入れた point: 旧 id、repo_id / rel_path 無し。"""
    fp = f"{repo_dir_name}/{rel}"
    for c in chunk_markdown(TEXT):
        qd.cols[COL][make_id(f"{fp}:{c['chunk_index']}")] = (
            [0.1],
            {"repo": repo_dir_name, "file_path": fp, "section": c["section"]},
        )


def _count(qd):
    return len(qd.cols[COL])


def test_ingest_writes_repo_id_and_rel_path_ids(tmp_path, qd):
    r = _repo(tmp_path, "proj")
    rid = repo_root_id(r)
    _ingest(r / "docs" / "a.md")
    assert set(qd.cols[COL]) == {make_id(f"{rid}:docs/a.md:{i}") for i in range(2)}
    payload = next(iter(qd.cols[COL].values()))[1]
    assert payload["repo_id"] == rid and payload["rel_path"] == "docs/a.md"
    assert payload["file_path"] == "proj/docs/a.md" and payload["repo"] == "proj"


def test_renaming_the_directory_keeps_ids_and_does_not_orphan(tmp_path, qd):
    r = _repo(tmp_path, "proj")
    _ingest(r / "docs" / "a.md")
    before = set(qd.cols[COL])
    moved = tmp_path / "owner-proj"
    r.rename(moved)
    _repo_info.cache_clear()
    _ingest(moved / "docs" / "a.md")
    assert set(qd.cols[COL]) == before
    assert {p["file_path"] for _, p in qd.cols[COL].values()} == {"owner-proj/docs/a.md"}


def test_two_repos_with_the_same_dir_name_do_not_collide(tmp_path, qd):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    a, b = _repo(tmp_path / "x", "forge", seed="a"), _repo(tmp_path / "y", "forge", seed="b")
    _ingest(a / "docs" / "a.md")
    _ingest(b / "docs" / "a.md")
    assert _count(qd) == 4


@pytest.mark.parametrize("migrate_first", [True, False])
def test_migration_and_ingest_in_either_order_leave_no_duplicates(tmp_path, qd, migrate_first):
    r = _repo(tmp_path, "proj")
    rid = repo_root_id(r)
    _seed_legacy(qd, "proj", "docs/a.md")
    assert _count(qd) == 2

    def migrate():
        mig.migrate(qd, [COL], [r], apply=True, out=lambda *_: None)

    if migrate_first:
        migrate()
        assert _count(qd) == 2
        _ingest(r / "docs" / "a.md")
    else:
        _ingest(r / "docs" / "a.md")
        assert _count(qd) == 2  # 旧 id の point は置き換わり、重複しない
        migrate()
    expected = {make_id(f"{rid}:docs/a.md:{i}") for i in range(2)}
    assert set(qd.cols[COL]) == expected
    assert all(
        p["repo_id"] == rid and p["rel_path"] == "docs/a.md" for _, p in qd.cols[COL].values()
    )


def test_failed_chunk_keeps_its_legacy_point_and_new_ones_replace_the_rest(tmp_path, qd):
    r = _repo(tmp_path, "proj")
    rid = repo_root_id(r)
    _seed_legacy(qd, "proj", "docs/a.md")

    def flaky(text):
        if text.startswith("Second"):
            raise DistillError("down")
        return "ok"

    _ingest(r / "docs" / "a.md", distill=flaky)
    assert set(qd.cols[COL]) == {
        make_id(f"{rid}:docs/a.md:0"),  # 成功: 新 id に置換
        make_id("proj/docs/a.md:1"),  # 失敗: 旧 id の point を残す
    }


def test_failed_chunk_keeps_its_new_point_too(tmp_path, qd):
    r = _repo(tmp_path, "proj")
    rid = repo_root_id(r)
    _ingest(r / "docs" / "a.md")
    _ingest(r / "docs" / "a.md", distill=lambda t: (_ for _ in ()).throw(DistillError("x")))
    assert set(qd.cols[COL]) == {make_id(f"{rid}:docs/a.md:{i}") for i in range(2)}


def test_deleted_file_removes_new_and_legacy_points(tmp_path, qd):
    r = _repo(tmp_path, "proj")
    _seed_legacy(qd, "proj", "docs/a.md")
    _ingest(r / "docs" / "a.md")
    (r / "docs" / "a.md").unlink()
    _ingest(r / "docs" / "a.md")
    assert _count(qd) == 0


def test_without_repo_id_the_old_id_and_file_path_scope_are_used(tmp_path, qd):
    d = tmp_path / "plain"
    d.mkdir()
    md = d / "a.md"
    md.write_text(TEXT)
    _ingest(md)
    key = str(md.resolve())
    assert set(qd.cols[COL]) == {make_id(f"{key}:{i}") for i in range(2)}
    assert all("repo_id" not in p for _, p in qd.cols[COL].values())
    md.unlink()
    _ingest(md)
    assert _count(qd) == 0


def test_shallow_clone_falls_back_to_the_old_id(tmp_path, qd):
    r = _repo(tmp_path, "proj")
    (r / "docs" / "b.md").write_text("more\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "second")
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{r}", str(shallow)],
        check=True,
        capture_output=True,
    )
    assert repo_root_id(shallow) is None
    _ingest(shallow / "docs" / "a.md")
    assert set(qd.cols[COL]) == {make_id(f"shallow/docs/a.md:{i}") for i in range(2)}
    assert all("repo_id" not in p for _, p in qd.cols[COL].values())
