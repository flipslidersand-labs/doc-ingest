"""scripts/migrate_repo_id.py と doc_ingest.core.doc_key.repo_root_id (#410)。実 Qdrant には繋がない。"""

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from doc_ingest.core.doc_key import _repo_info, repo_root_id
from doc_ingest.core.ids import make_id

_spec = importlib.util.spec_from_file_location(
    "migrate_repo_id", Path(__file__).parent.parent / "scripts" / "migrate_repo_id.py"
)
mig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mig)


def _git(cwd, *args):
    subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
        check=True,
        capture_output=True,
    )


def _repo(parent, name, commit=True):
    root = parent / name
    root.mkdir()
    _git(root, "init", "-q")
    if commit:
        (root / "a.md").write_text("x\n")
        _git(root, "add", ".")
        _git(root, "commit", "-q", "-m", "init")
    return root


def _head(root):
    r = subprocess.run(
        ["git", "-C", str(root), "rev-list", "--max-parents=0", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout.split()


@pytest.fixture(autouse=True)
def _clear_cache():
    _repo_info.cache_clear()
    yield
    _repo_info.cache_clear()


def test_root_id_is_12_hex_of_root_commit_and_survives_rename(tmp_path):
    r = _repo(tmp_path, "one")
    rid = repo_root_id(r)
    assert rid == _head(r)[0][:12]
    r.rename(tmp_path / "two")
    assert repo_root_id(tmp_path / "two") == rid


def test_root_id_none_without_commits_or_git(tmp_path):
    assert repo_root_id(_repo(tmp_path, "empty", commit=False)) is None
    plain = tmp_path / "plain"
    plain.mkdir()
    assert repo_root_id(plain) is None


def test_root_id_none_for_shallow_clone(tmp_path):
    src = _repo(tmp_path, "src")
    (src / "b.md").write_text("y\n")
    _git(src, "add", ".")
    _git(src, "commit", "-q", "-m", "second")
    dst = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{src}", str(dst)],
        check=True,
        capture_output=True,
    )
    assert repo_root_id(dst) is None


def test_root_id_is_smallest_of_multiple_roots(tmp_path):
    r = _repo(tmp_path, "multi")
    base = subprocess.run(
        ["git", "-C", str(r), "branch", "--show-current"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    _git(r, "checkout", "-q", "--orphan", "other")
    (r / "o.md").write_text("o\n")
    _git(r, "add", "o.md")
    _git(r, "commit", "-q", "-m", "orphan root")
    _git(r, "checkout", "-q", "-f", base)
    _git(r, "merge", "-q", "--allow-unrelated-histories", "-m", "m", "other")
    roots = _head(r)
    assert len(roots) == 2
    assert repo_root_id(r) == min(roots)[:12]


class FakeQdrant:
    """scroll / upsert / delete だけを持つメモリ上の collection (id -> (vector, payload))。"""

    def __init__(self, data):
        self.cols = {c: dict(d) for c, d in data.items()}
        self.writes = 0

    def scroll(self, collection_name, limit, offset=None, **_):
        items = list(self.cols[collection_name].items())
        start = offset or 0
        page = items[start : start + limit]
        recs = [SimpleNamespace(id=i, vector=v, payload=p) for i, (v, p) in page]
        return recs, (start + limit if start + limit < len(items) else None)

    def collection_exists(self, name):
        return name in self.cols

    def retrieve(self, collection_name, ids, **_):
        col = self.cols[collection_name]
        return [SimpleNamespace(id=i) for i in ids if i in col]

    def upsert(self, collection_name, points):
        if getattr(self, "fail_upsert", False):
            raise RuntimeError("boom")
        self.writes += 1
        for p in points:
            self.cols[collection_name][p.id] = (p.vector, p.payload)

    def delete(self, collection_name, points_selector):
        self.writes += 1
        for i in points_selector:
            del self.cols[collection_name][i]


def _old(repo, path, i, **extra):
    fp = f"{repo}/{path}"
    return make_id(f"{fp}:{i}"), ([float(i)], {"repo": repo, "file_path": fp, **extra})


def _data(*entries):
    return {"design": dict(entries), "notes": {}}


def test_apply_moves_points_with_vectors_and_is_idempotent(tmp_path):
    r = _repo(tmp_path, "proj")
    rid = repo_root_id(r)
    entries = [_old("proj", "a.md", i) for i in range(3)] + [_old("proj", "b.md", 0)]
    c = FakeQdrant(_data(*entries))
    old_ids = set(c.cols["design"])
    mig.migrate(c, ["design", "notes"], [r], apply=True, out=lambda *_: None)
    new = c.cols["design"]
    assert len(new) == 4 and not old_ids & set(new)  # 件数一致・旧 id 無し・新 id 重複無し
    assert make_id(f"{rid}:a.md:2") in new
    vec, payload = new[make_id(f"{rid}:a.md:2")]
    assert vec == [2.0] and payload["repo_id"] == rid and payload["file_path"] == "proj/a.md"
    assert payload["rel_path"] == "a.md"
    snapshot, writes = dict(new), c.writes
    res = mig.migrate(c, ["design", "notes"], [r], apply=True, out=lambda *_: None)
    assert c.cols["design"] == snapshot and c.writes == writes
    assert res["design"]["target"] == 0


def test_dry_run_writes_nothing(tmp_path):
    r = _repo(tmp_path, "proj")
    c = FakeQdrant(_data(_old("proj", "a.md", 0)))
    before = dict(c.cols["design"])
    res = mig.migrate(c, ["design"], [r], apply=False, out=lambda *_: None)
    assert c.writes == 0 and c.cols["design"] == before
    assert res["design"]["target"] == 1 and res["design"]["migrated"] == 1


def test_name_with_two_root_shas_is_reported_not_touched(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    a = _repo(tmp_path / "x", "dup")
    b = _repo(tmp_path / "y", "dup")
    (b / "a.md").write_text("different\n")
    _git(b, "commit", "-q", "-a", "--amend", "-m", "other root")
    assert repo_root_id(a) != repo_root_id(b)
    c = FakeQdrant(_data(_old("dup", "a.md", 0)))
    before = dict(c.cols["design"])
    lines = []
    res = mig.migrate(c, ["design"], [a, b], apply=True, out=lines.append)
    assert c.cols["design"] == before and c.writes == 0
    assert res["design"]["report_only"] == 1 and any("複数" in ln or "種類" in ln for ln in lines)


def test_unknown_repo_and_unrecoverable_index_are_left_alone(tmp_path):
    r = _repo(tmp_path, "proj")
    lost = ("some-uuid", ([0.0], {"repo": "proj", "file_path": "proj/a.md"}))
    c = FakeQdrant(_data(_old("other", "a.md", 0), lost))
    before = dict(c.cols["design"])
    res = mig.migrate(c, ["design"], [r], apply=True, out=lambda *_: None)
    assert c.cols["design"] == before
    assert res["design"] == {
        "target": 2,
        "migrated": 0,
        "old_only": 0,
        "report_only": 1,
        "skipped": 1,
    }


def test_main_requires_a_repo_path():
    with pytest.raises(SystemExit):
        mig.main([], client=FakeQdrant({}))


def test_main_apply_without_paths_exits_before_connecting_or_writing(capsys):
    c = FakeQdrant(_data(_old("proj", "a.md", 0)))
    before = dict(c.cols["design"])
    with pytest.raises(SystemExit) as e:
        mig.main(["--apply"], client=c)
    assert e.value.code == 2
    assert c.writes == 0 and c.cols["design"] == before
    assert "接続先" not in capsys.readouterr().out


def _new_id(rid, path, i):
    return make_id(f"{rid}:{path}:{i}")


def test_upsert_failure_does_not_delete_old(tmp_path):
    r = _repo(tmp_path, "proj")
    c = FakeQdrant(_data(_old("proj", "a.md", 0)))
    c.fail_upsert = True
    before = dict(c.cols["design"])
    with pytest.raises(RuntimeError):
        mig.migrate(c, ["design"], [r], apply=True, out=lambda *_: None)
    assert c.cols["design"] == before


def test_rerun_after_stop_between_upsert_and_delete_removes_only_old(tmp_path):
    r = _repo(tmp_path, "proj")
    rid = repo_root_id(r)
    old_id, (vec, payload) = _old("proj", "a.md", 0)
    nid = _new_id(rid, "a.md", 0)
    c = FakeQdrant(_data((old_id, (vec, payload))))
    c.cols["design"][nid] = ([9.0], {**payload, "repo_id": rid})  # 前回 upsert 済み
    res = mig.migrate(c, ["design"], [r], apply=True, out=lambda *_: None)
    assert list(c.cols["design"]) == [nid] and c.cols["design"][nid][0] == [9.0]
    assert res["design"]["old_only"] == 1 and res["design"]["migrated"] == 0


def test_existing_new_id_is_never_overwritten_and_dry_run_reports_it(tmp_path):
    r = _repo(tmp_path, "proj")
    rid = repo_root_id(r)
    old_id, (vec, payload) = _old("proj", "a.md", 0)
    nid = _new_id(rid, "a.md", 0)
    c = FakeQdrant(_data((old_id, (vec, payload))))
    c.cols["design"][nid] = ([9.0], {"repo_id": rid, "newer": True})
    lines = []
    res = mig.migrate(c, ["design"], [r], apply=False, out=lines.append)
    assert c.writes == 0 and res["design"]["old_only"] == 1
    assert any("新 id 既存" in ln for ln in lines)
    mig.migrate(c, ["design"], [r], apply=True, out=lambda *_: None)
    assert c.cols["design"][nid] == ([9.0], {"repo_id": rid, "newer": True})
    assert old_id not in c.cols["design"]


def test_missing_collection_is_reported_with_zero_counts(tmp_path):
    r = _repo(tmp_path, "proj")
    c = FakeQdrant({"design": {}})
    lines = []
    res = mig.migrate(c, ["design", "notes"], [r], apply=False, out=lines.append)
    assert res["notes"]["target"] == 0 and any("コレクション無し" in ln for ln in lines)


def _fake_settings(monkeypatch, url):
    monkeypatch.setattr(mig, "get_settings", lambda: SimpleNamespace(qdrant_url=url))


def test_main_apply_prints_host_and_target_count_first_without_secrets(
    tmp_path, monkeypatch, capsys
):
    r = _repo(tmp_path, "proj")
    _fake_settings(monkeypatch, "https://user:pw@qdrant.example.com:6333/p?api-key=SECRET#frag")
    c = FakeQdrant(_data(_old("proj", "a.md", 0), _old("proj", "a.md", 1)))
    assert mig.main([str(r), "design", "--apply"], client=c) == 0
    out = capsys.readouterr().out
    head = out.splitlines()[:2]
    assert "qdrant.example.com:6333" in head[0]
    assert "対象 2" in head[1]
    for secret in ("user", "pw", "SECRET", "frag"):
        assert secret not in out
    assert c.writes > 0


def test_main_defaults_to_dry_run_and_still_prints_target(tmp_path, monkeypatch, capsys):
    r = _repo(tmp_path, "proj")
    _fake_settings(monkeypatch, "http://localhost:6333")
    c = FakeQdrant(_data(_old("proj", "a.md", 0)))
    before = dict(c.cols["design"])
    assert mig.main([str(r), "design"], client=c) == 0
    out = capsys.readouterr().out
    assert c.writes == 0 and c.cols["design"] == before
    assert "localhost:6333" in out.splitlines()[0] and "対象 1" in out.splitlines()[1]
    assert "dry-run" in out
