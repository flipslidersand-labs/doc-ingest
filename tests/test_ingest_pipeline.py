"""doc_ingest/core/ingest_pipeline.ingest_markdown_files の契約(payload 組み立てと順序)。"""

from pathlib import Path

import pytest

from doc_ingest.core.distiller import DistillError
from doc_ingest.core.ids import make_id
from doc_ingest.core.ingest_pipeline import IngestResult, ingest_markdown_files
from tests.conftest import override_settings


def _run(path, **kw):
    ingest_markdown_files(
        [path],
        collection="col",
        source_label="label",
        distill_fn=lambda t: f"D:{t[:3]}",
        git_sha="sha123",
        now="2026-11-01T00:00:00+00:00",
        **kw,
    )


def test_payload_fields_are_populated(mocker, tmp_path):
    md = tmp_path / "a.md"
    md.write_text("## Section\n" + "content " * 20)
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
    mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

    _run(md)

    coll, points = mock_upsert.call_args.args
    assert coll == "col"
    assert len(points) >= 1
    p = points[0]
    assert p["id"] == make_id(f"{md}:0")
    assert p["source"] == "label"
    assert p["trust"] == "internal"
    assert p["file_path"] == str(md)
    assert p["git_sha"] == "sha123"
    assert p["ingested_at"] == "2026-11-01T00:00:00+00:00"
    assert p["text"].startswith("D:")
    assert "section" in p


def test_upsert_precedes_stale_delete(mocker, tmp_path):
    md = tmp_path / "a.md"
    md.write_text("## Section\n" + "content " * 20)
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=["stale-id"])
    calls = mocker.Mock()
    mocker.patch("doc_ingest.core.qdrant.upsert", calls.upsert)
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids", calls.delete)

    _run(md)

    assert [c[0] for c in calls.mock_calls] == ["upsert", "delete"]
    assert calls.delete.call_args.args == ("col", ["stale-id"])


def _two_sections(tmp_path):
    md = tmp_path / "a.md"
    md.write_text("## First\n" + "alpha " * 60 + "\n\n## Second\n" + "beta " * 60)
    return md


def _fail_on_second(text):
    if text.startswith("Second"):
        raise DistillError("both backends failed")
    return "ok"


def test_failed_chunk_is_not_embedded_and_counted(mocker, tmp_path):
    md = _two_sections(tmp_path)
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
    mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

    failed = ingest_markdown_files(
        [md], collection="c", source_label="l", distill_fn=_fail_on_second, git_sha="s", now="n"
    )

    points = mock_upsert.call_args.args[1]
    assert failed == IngestResult(files_failed=0, chunks_skipped=1)
    assert [p["section"] for p in points] == ["First"]
    assert all(p["text"] == "ok" for p in points)  # 原文断片が要約として混入しない


def test_failed_chunk_keeps_its_existing_point(mocker, tmp_path):
    """一時障害で要約に失敗したチャンクの既存 point を stale として消さない。"""
    md = _two_sections(tmp_path)
    second_id = make_id(f"{md}:1")
    gone_id = "no-longer-exists"
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[second_id, gone_id])
    mocker.patch("doc_ingest.core.qdrant.upsert")
    mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

    ingest_markdown_files(
        [md], collection="c", source_label="l", distill_fn=_fail_on_second, git_sha="s", now="n"
    )

    assert mock_delete.call_args.args == ("c", [gone_id])


def test_all_success_returns_zero(mocker, tmp_path):
    md = _two_sections(tmp_path)
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
    mocker.patch("doc_ingest.core.qdrant.upsert")
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
    assert ingest_markdown_files(
        [md], collection="c", source_label="l", distill_fn=lambda t: "ok", git_sha="s", now="n"
    ) == IngestResult(0, 0)


def test_distill_workers_default_is_serial(monkeypatch):
    """llama-server は長い入力の並列で全滅する(n_ctx 共有)ので既定は直列。"""
    from doc_ingest.core.config import load_settings

    assert load_settings({}).distill_workers == 1
    assert load_settings({"DISTILL_WORKERS": "3"}).distill_workers == 3


def _git_repo(parent, name):
    import subprocess

    root = parent / name
    root.mkdir()
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True, capture_output=True)
    (root / "CLAUDE.md").write_text("## Section\n" + "content " * 30)
    return root


def test_same_filename_in_two_repos_does_not_collide_or_delete_each_other(mocker, tmp_path):
    """#216: 別リポの CLAUDE.md が同じ point を上書きし、stale 削除で互いに消し合っていた。"""
    from doc_ingest.core.doc_key import _repo_info

    _repo_info.cache_clear()
    a, b = _git_repo(tmp_path, "repoA"), _git_repo(tmp_path, "repoB")
    lookups = []
    mocker.patch(
        "doc_ingest.core.qdrant.ids_by_payload",
        side_effect=lambda coll, key, val: lookups.append((key, val)) or [],
    )
    up = mocker.patch("doc_ingest.core.qdrant.upsert")
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

    for repo in (a, b):
        ingest_markdown_files(
            [repo / "CLAUDE.md"],
            collection="design",
            source_label="design-doc",
            distill_fn=lambda t: "ok",
            git_sha="s",
            now="n",
        )

    ids = [call.args[1][0]["id"] for call in up.call_args_list]
    assert ids[0] != ids[1]
    # ID は「どこに置いたか」ではなく識別子から作られる (フック=相対 / 手動=絶対でも同じになる前提)
    assert ids == [make_id("repoA/CLAUDE.md:0"), make_id("repoB/CLAUDE.md:0")]
    assert lookups == [("file_path", "repoA/CLAUDE.md"), ("file_path", "repoB/CLAUDE.md")]
    payloads = [call.args[1][0] for call in up.call_args_list]
    assert [(p["repo"], p["file_path"]) for p in payloads] == [
        ("repoA", "repoA/CLAUDE.md"),
        ("repoB", "repoB/CLAUDE.md"),
    ]
    _repo_info.cache_clear()


def test_file_outside_git_gets_an_explicit_no_repo_marker(mocker, tmp_path):
    """repo を空にすると、移行スクリプトが「未移行 (repo 無し)」と区別できない。"""
    md = tmp_path / "loose.md"
    md.write_text("## Section\n" + "content " * 30)
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
    up = mocker.patch("doc_ingest.core.qdrant.upsert")
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
    ingest_markdown_files(
        [md], collection="c", source_label="l", distill_fn=lambda t: "ok", git_sha="s", now="n"
    )
    p = up.call_args.args[1][0]
    assert p["repo"] == "-" and p["file_path"] == str(md.resolve())


def test_failed_chunk_keeps_its_existing_point_inside_a_git_repo(mocker, tmp_path):
    """要約に失敗したチャンクの既存 point を守る ID も、識別子 (<repo>/<path>) から作る (#185 × #216)。"""
    from doc_ingest.core.doc_key import _repo_info

    _repo_info.cache_clear()
    repo = _git_repo(tmp_path, "repoA")
    doc = repo / "docs.md"
    doc.write_text("## First\n" + "alpha " * 60 + "\n\n## Second\n" + "beta " * 60)
    second_id = make_id("repoA/docs.md:1")
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[second_id, "gone"])
    mocker.patch("doc_ingest.core.qdrant.upsert")
    delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

    ingest_markdown_files(
        [doc],
        collection="design",
        source_label="design-doc",
        distill_fn=_fail_on_second,
        git_sha="s",
        now="n",
    )

    assert delete.call_args.args == ("design", ["gone"])
    _repo_info.cache_clear()


def test_hook_flow_renaming_a_japanese_note_replaces_its_points(mocker, tmp_path, monkeypatch):
    """#217: post-commit フックの流れ全体。日本語名のノートをリネームすると、
    旧パスの point が消え、新パスの point が作られる (以前は日本語パスが引用符つきで読めず、
    リネームは新パスしか返らず、削除されたファイルは無視されていた)。"""
    import subprocess

    from doc_ingest.core.doc_key import _repo_info

    _repo_info.cache_clear()
    vault = tmp_path / "vault"
    (vault / "10-projects").mkdir(parents=True)
    g = ["git", "-C", str(vault), "-c", "user.email=t@e.com", "-c", "user.name=t"]
    subprocess.run(["git", "-C", str(vault), "init", "-q"], check=True)
    (vault / "10-projects" / "日本語のノート.md").write_text("## 節\n" + "内容 " * 40)
    subprocess.run([*g, "add", "10-projects/日本語のノート.md"], check=True)
    subprocess.run([*g, "commit", "-q", "-m", "one"], check=True)
    subprocess.run(
        [*g, "mv", "10-projects/日本語のノート.md", "10-projects/改名したノート.md"], check=True
    )
    subprocess.run([*g, "commit", "-q", "-m", "rename"], check=True)
    monkeypatch.chdir(vault)  # フックは各リポのルートで走る

    old_key = "vault/10-projects/日本語のノート.md"
    mocker.patch(
        "doc_ingest.core.qdrant.ids_by_doc",
        side_effect=lambda coll, rid, rel, fp: ["old-point"] if fp == old_key else [],
    )
    up = mocker.patch("doc_ingest.core.qdrant.upsert")
    delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
    mocker.patch("doc_ingest.ingest.notes.distill_text", return_value="要約")

    from doc_ingest.ingest.notes import ingest_notes

    ingest_notes()

    assert [p["file_path"] for p in up.call_args[0][1]] == ["vault/10-projects/改名したノート.md"]
    delete.assert_called_once_with("notes", ["old-point"])
    _repo_info.cache_clear()


class TestSymlinksAreNotIngested:
    """#224: フック経路のパスは assert_safe_path を通らず、exists()/read_text() が symlink を辿った。
    リポにマージされた docs/x.md -> ~/.ssh/... の中身が LLM と Qdrant に入りえた。"""

    SECRET = "DUMMY-SECRET-CONTENT"

    @pytest.fixture
    def env(self, mocker, tmp_path):
        import subprocess

        from doc_ingest.core.doc_key import _repo_info

        _repo_info.cache_clear()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.md").write_text("## Key\n" + (self.SECRET + " ") * 60)
        repo = tmp_path / "repo"
        (repo / "docs").mkdir(parents=True)
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
        (repo / "docs" / "real.md").write_text("## Real\n" + "genuine content " * 40)
        self.up = mocker.patch("doc_ingest.core.qdrant.upsert")
        self.delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        self.ids = mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        self.seen = []
        yield repo, outside
        _repo_info.cache_clear()

    def _run(self, *paths):
        return ingest_markdown_files(
            list(paths),
            collection="design",
            source_label="d",
            distill_fn=lambda t: self.seen.append(t) or "summary",
            git_sha="s",
            now="n",
        )

    def test_a_file_symlink_to_outside_is_skipped_and_its_content_never_reaches_the_llm(
        self, env, monkeypatch
    ):
        repo, outside = env
        (repo / "docs" / "leak.md").symlink_to(outside / "secret.md")
        monkeypatch.chdir(repo)
        self._run(Path("docs/leak.md"))
        assert not any(self.SECRET in t for t in self.seen)
        self.up.assert_not_called()

    def test_a_symlinked_directory_to_outside_is_skipped(self, env, monkeypatch):
        repo, outside = env
        (repo / "linked").symlink_to(outside)
        monkeypatch.chdir(repo)
        self._run(Path("linked/secret.md"))
        assert not any(self.SECRET in t for t in self.seen)
        self.up.assert_not_called()

    def test_a_symlink_inside_the_repo_is_skipped_too(self, env, monkeypatch):
        """リンク先 (real.md) は別途取り込まれる。symlink 自体は文書ではない。"""
        repo, _ = env
        (repo / "docs" / "alias.md").symlink_to(repo / "docs" / "real.md")
        monkeypatch.chdir(repo)
        self._run(Path("docs/alias.md"))
        self.up.assert_not_called()

    def test_a_normal_file_next_to_the_symlinks_is_still_ingested(self, env, monkeypatch):
        repo, outside = env
        (repo / "docs" / "leak.md").symlink_to(outside / "secret.md")
        monkeypatch.chdir(repo)
        self._run(Path("docs/leak.md"), Path("docs/real.md"))
        assert self.up.call_count == 1
        assert self.up.call_args[0][1][0]["file_path"] == "repo/docs/real.md"

    def test_points_of_a_path_that_became_a_symlink_are_removed(self, env, monkeypatch):
        """文書だったパスが symlink に置き換わったら、古い point は残さない。"""
        repo, outside = env
        (repo / "docs" / "now_link.md").symlink_to(outside / "secret.md")
        self.ids.return_value = ["old-1", "old-2"]
        monkeypatch.chdir(repo)
        self._run(Path("docs/now_link.md"))
        self.delete.assert_called_once_with("design", ["old-1", "old-2"])
        self.up.assert_not_called()

    def test_points_of_a_path_that_became_a_dangling_symlink_are_removed(self, env, monkeypatch):
        """#352: リンク切れ symlink では exists() が偽になり、解決後 (存在しないリンク先) の key で
        消そうとして、元の key の旧チャンクが残った。symlink 自身 (解決前) の key で消す。"""
        repo, _ = env
        (repo / "docs" / "gone.md").symlink_to(repo / "docs" / "missing-target.md")
        self.ids.side_effect = lambda coll, key, val: (
            ["old-1", "old-2"] if val == "repo/docs/gone.md" else []
        )
        monkeypatch.chdir(repo)
        self._run(Path("docs/gone.md"))
        self.delete.assert_called_once_with("design", ["old-1", "old-2"])
        self.up.assert_not_called()

    def test_a_dangling_symlink_to_outside_the_repo_removes_its_own_points(self, env, monkeypatch):
        repo, outside = env
        (repo / "docs" / "gone.md").symlink_to(outside / "missing.md")
        self.ids.side_effect = lambda coll, key, val: (
            ["old-1"] if val == "repo/docs/gone.md" else []
        )
        monkeypatch.chdir(repo)
        self._run(Path("docs/gone.md"))
        self.delete.assert_called_once_with("design", ["old-1"])
        self.up.assert_not_called()

    def test_a_file_under_a_dangling_symlinked_directory_removes_its_own_points(
        self, env, monkeypatch
    ):
        """親ディレクトリがリンク切れ symlink になった場合も、元の key の旧チャンクを消す。"""
        repo, outside = env
        (repo / "linked").symlink_to(outside / "missing-dir")
        self.ids.side_effect = lambda coll, key, val: ["old-1"] if val == "repo/linked/a.md" else []
        monkeypatch.chdir(repo)
        self._run(Path("linked/a.md"))
        self.delete.assert_called_once_with("design", ["old-1"])
        self.up.assert_not_called()

    def test_a_plainly_deleted_file_still_removes_its_points(self, env, monkeypatch):
        repo, _ = env
        self.ids.side_effect = lambda coll, key, val: (
            ["old-1"] if val == "repo/docs/deleted.md" else []
        )
        monkeypatch.chdir(repo)
        self._run(Path("docs/deleted.md"))
        self.delete.assert_called_once_with("design", ["old-1"])

    def test_removing_a_symlink_never_deletes_the_points_of_its_target(self, env, monkeypatch):
        """#296: 削除は symlink 自身のキーで行う。解決後のキー(リンク先)だと別文書の point が消える。"""
        repo, _ = env
        (repo / "docs" / "alias.md").symlink_to(repo / "docs" / "real.md")
        monkeypatch.chdir(repo)
        self._run(Path("docs/alias.md"))
        queried = [c.args[-1] if c.args else c.kwargs for c in self.ids.call_args_list]
        assert "repo/docs/real.md" not in str(queried)
        assert "repo/docs/alias.md" in str(queried)

    def test_a_skip_is_logged(self, env, monkeypatch, caplog):
        import logging

        repo, outside = env
        (repo / "docs" / "leak.md").symlink_to(outside / "secret.md")
        monkeypatch.chdir(repo)
        with caplog.at_level(logging.WARNING, logger="doc_ingest.core.ingest_pipeline"):
            self._run(Path("docs/leak.md"))
        assert "skipping" in caplog.text and "symlink" in caplog.text
        assert "docs/leak.md" in caplog.text  # 原因の symlink のパス (リポ内) が分かる
        assert str(outside) not in caplog.text  # リポ外の実パスは出さない

    def test_a_symlink_outside_any_git_repo_is_skipped_too(self, mocker, tmp_path):
        """git 管理外でも symlink そのものは取り込まない。"""
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        up = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        real = tmp_path / "real.md"
        real.write_text("## S\n" + "content " * 40)
        link = tmp_path / "link.md"
        link.symlink_to(real)
        ingest_markdown_files(
            [link], collection="c", source_label="l", distill_fn=lambda t: "s", git_sha="s", now="n"
        )
        up.assert_not_called()


class TestSizeAndChunkLimits:
    """巨大なファイル・大量のチャンクで LLM 要約と埋め込みが際限なく走らない (#224)。"""

    def test_a_file_over_the_byte_limit_is_skipped_without_deleting_points(self, mocker, tmp_path):
        md = tmp_path / "huge.md"
        md.write_text("## S\n" + "content " * 50)
        override_settings(max_local_bytes=10)
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=["old"])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        distill = mocker.Mock(return_value="d")

        ingest_markdown_files(
            [md], collection="col", source_label="l", distill_fn=distill, git_sha="s", now="n"
        )

        distill.assert_not_called()
        mock_upsert.assert_not_called()
        mock_delete.assert_not_called()

    def test_default_byte_limit_is_10_mib(self):
        from doc_ingest.core.config import load_settings

        assert load_settings({}).max_local_bytes == 10 * 1024 * 1024
        assert load_settings({"MAX_LOCAL_BYTES": "5"}).max_local_bytes == 5

    def test_a_file_exactly_at_the_byte_limit_is_ingested(self, mocker, tmp_path):
        md = tmp_path / "edge.md"
        md.write_text("## S\n" + "content " * 20)
        override_settings(max_local_bytes=md.stat().st_size)
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        _run(md)

        mock_upsert.assert_called_once()

    def test_chunks_over_the_cap_are_not_distilled(self, mocker, tmp_path):
        md = tmp_path / "many.md"
        md.write_text("".join(f"## S{i}\n" + "content " * 20 + "\n" for i in range(8)))
        override_settings(max_chunks_per_doc=3)
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        distill = mocker.Mock(return_value="d")

        ingest_markdown_files(
            [md], collection="col", source_label="l", distill_fn=distill, git_sha="s", now="n"
        )

        assert distill.call_count == 3
        assert len(mock_upsert.call_args.args[1]) == 3


class TestIngestChangedOrFile:
    """design / notes が共有する入口: file 指定か、変更ファイルの一覧か。"""

    @staticmethod
    def _run(mocker, file, changed):
        from pathlib import Path

        # 不存在の明示指定は失敗になる (#492)。ここでは存在するものとして扱う
        mocker.patch("doc_ingest.core.ingest_pipeline.Path.exists", return_value=True)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc1234")
        safe = mocker.patch(
            "doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=Path("safe.md")
        )
        ingest = mocker.patch(
            "doc_ingest.core.ingest_pipeline.ingest_markdown_files", return_value=IngestResult()
        )
        from doc_ingest.core.ingest_pipeline import ingest_changed_or_file

        ingest_changed_or_file(
            file,
            is_target=lambda p: True,
            changed=changed,
            collection="c",
            source_label="s",
            distill_fn=str,
            nothing_msg="nothing here",
        )
        return safe, ingest

    def test_git_sha_comes_from_the_repo_of_the_file_not_the_cwd(self, mocker):
        """#493: 別リポのファイルを絶対パスで渡しても、cwd のリポの SHA を記録しない。"""
        from pathlib import Path

        head = mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc1234")
        mocker.patch("doc_ingest.core.ingest_pipeline.Path.exists", return_value=True)  # #492
        mocker.patch(
            "doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=Path("safe.md")
        )
        ingest = mocker.patch(
            "doc_ingest.core.ingest_pipeline.ingest_markdown_files", return_value=IngestResult()
        )
        from doc_ingest.core.ingest_pipeline import ingest_changed_or_file

        ingest_changed_or_file(
            "/other/repo/docs/a.md",
            is_target=lambda p: True,
            changed=list,
            collection="c",
            source_label="s",
            distill_fn=str,
            nothing_msg="nothing here",
        )
        head.assert_called_once_with(Path("/other/repo/docs"))
        assert ingest.call_args.kwargs["git_sha"] == "abc1234"

    def test_file_is_validated_and_the_changed_list_is_not_consulted(self, mocker):
        changed = mocker.Mock(return_value=[])
        safe, ingest = self._run(mocker, "a.md", changed)
        safe.assert_called_once_with("a.md")
        changed.assert_not_called()
        kwargs = ingest.call_args.kwargs
        assert ingest.call_args.args[0] == [Path("a.md")]
        assert (kwargs["collection"], kwargs["source_label"], kwargs["git_sha"]) == (
            "c",
            "s",
            "abc1234",
        )

    def test_without_file_the_changed_files_are_ingested(self, mocker):
        from pathlib import Path

        safe, ingest = self._run(mocker, None, lambda: [Path("x.md")])
        safe.assert_not_called()
        assert ingest.call_args.args[0] == [Path("x.md")]

    def test_nothing_to_ingest_logs_and_returns(self, mocker, caplog):
        import logging

        with caplog.at_level(logging.DEBUG, logger="doc_ingest.core.ingest_pipeline"):
            _, ingest = self._run(mocker, None, list)
        ingest.assert_not_called()
        assert "nothing here" in caplog.text


def test_changed_matching_keeps_only_target_files(mocker):
    from pathlib import Path

    mocker.patch(
        "doc_ingest.core.ingest_pipeline.changed_files", return_value=[Path("a.md"), Path("b.txt")]
    )
    from doc_ingest.core.ingest_pipeline import changed_matching

    assert changed_matching(lambda p: p.suffix == ".md") == [Path("a.md")]


class TestChangedMatchingRemovable:
    """is_removable lets deleted paths through is_target; existing ones still need is_target (#428)."""

    @staticmethod
    def _setup(mocker, tmp_path, names, existing):
        from pathlib import Path

        for n in existing:
            (tmp_path / n).write_text("x")
        mocker.patch(
            "doc_ingest.core.ingest_pipeline.changed_files", return_value=[Path(n) for n in names]
        )
        mocker.patch(
            "doc_ingest.core.ingest_pipeline.resolve_from_cwd",
            side_effect=lambda paths: [tmp_path / p for p in paths],
        )

    def test_existing_non_target_removable_is_excluded(self, mocker, tmp_path):
        from doc_ingest.core.ingest_pipeline import changed_matching

        self._setup(mocker, tmp_path, ["a.txt"], existing=["a.txt"])
        assert changed_matching(lambda p: False, is_removable=lambda p: True) == []

    def test_missing_non_target_removable_is_kept(self, mocker, tmp_path):
        from doc_ingest.core.ingest_pipeline import changed_matching

        self._setup(mocker, tmp_path, ["a.txt"], existing=[])
        assert changed_matching(lambda p: False, is_removable=lambda p: True) == [
            tmp_path / "a.txt"
        ]

    def test_without_is_removable_missing_non_target_is_dropped(self, mocker, tmp_path):
        from doc_ingest.core.ingest_pipeline import changed_matching

        self._setup(mocker, tmp_path, ["a.txt"], existing=[])
        assert changed_matching(lambda p: False) == []

    def test_missing_path_not_removable_is_dropped(self, mocker, tmp_path):
        from doc_ingest.core.ingest_pipeline import changed_matching

        self._setup(mocker, tmp_path, ["a.txt"], existing=[])
        assert changed_matching(lambda p: False, is_removable=lambda p: False) == []

    def test_existing_target_is_kept_and_pairs_stay_aligned(self, mocker, tmp_path):
        from doc_ingest.core.ingest_pipeline import changed_matching

        self._setup(mocker, tmp_path, ["a.md", "b.txt", "c.md"], existing=["a.md", "b.txt"])
        got = changed_matching(lambda p: p.suffix == ".md", is_removable=lambda p: True)
        # a.md exists+target, b.txt exists non-target (out), c.md missing (kept as deletion)
        assert got == [tmp_path / "a.md", tmp_path / "c.md"]

    def test_unknown_repo_root_returns_empty(self, mocker):
        from pathlib import Path

        mocker.patch("doc_ingest.core.ingest_pipeline.changed_files", return_value=[Path("a.md")])
        mocker.patch("doc_ingest.core.ingest_pipeline.resolve_from_cwd", return_value=[])
        from doc_ingest.core.ingest_pipeline import changed_matching

        assert changed_matching(lambda p: True, is_removable=lambda p: True) == []

    def test_unknown_repo_root_warns(self, mocker, caplog):
        from pathlib import Path

        mocker.patch("doc_ingest.core.ingest_pipeline.changed_files", return_value=[Path("a.md")])
        mocker.patch("doc_ingest.core.git.repo_root", return_value=None)
        from doc_ingest.core.ingest_pipeline import changed_matching

        with caplog.at_level("WARNING"):
            assert changed_matching(lambda p: True, is_removable=lambda p: True) == []
        assert "could not determine the git repo root" in caplog.text


class TestPerFileIsolation:
    def test_exception_in_first_file_does_not_stop_the_second(self, mocker, tmp_path, caplog):
        bad = tmp_path / "bad.md"
        bad.write_bytes(b"\xff\xfe\x00invalid utf-8 \x80\x81")
        good = tmp_path / "good.md"
        good.write_text("## S\n" + "content " * 20)
        replace = mocker.patch("doc_ingest.core.ingest_pipeline.replace_points")

        with caplog.at_level("WARNING"):
            failed = ingest_markdown_files(
                [bad, good],
                collection="col",
                source_label="label",
                distill_fn=lambda t: "D",
                git_sha="sha",
                now="2026-11-01T00:00:00+00:00",
            )

        assert failed == IngestResult(files_failed=1, chunks_skipped=0)
        assert replace.call_count == 1
        assert replace.call_args.args[2].endswith("good.md")
        assert "bad.md" in caplog.text
        assert "UnicodeDecodeError" in caplog.text

    def test_changed_or_file_warns_with_failure_count(self, mocker, caplog):
        from doc_ingest.core.ingest_pipeline import ingest_changed_or_file

        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch(
            "doc_ingest.core.ingest_pipeline.ingest_markdown_files", return_value=IngestResult(2, 3)
        )
        with caplog.at_level("WARNING"):
            ingest_changed_or_file(
                None,
                is_target=lambda p: True,
                changed=lambda: [Path("x.md")],
                collection="c",
                source_label="s",
                distill_fn=str,
                nothing_msg="n",
            )
        assert "2 file(s) failed, 3 chunk(s) skipped" in caplog.text


class TestExplicitFileSymlink:
    """#315: --file に渡した symlink が assert_safe_path の解決をすり抜け、指す先が取り込まれた。"""

    def test_symlink_passed_as_file_is_skipped_with_a_log(
        self, mocker, tmp_path, monkeypatch, caplog
    ):
        import logging

        from doc_ingest.core.doc_key import _repo_info
        from doc_ingest.core.ingest_pipeline import ingest_changed_or_file

        _repo_info.cache_clear()
        repo = tmp_path / "repo"
        (repo / "docs").mkdir(parents=True)
        (repo / ".git").mkdir()
        (repo / "docs" / "real.md").write_text("## Real\n" + "genuine content " * 40)
        (repo / "docs" / "link.md").symlink_to(repo / "docs" / "real.md")
        monkeypatch.chdir(repo)
        mocker.patch("doc_ingest.core.path_guard._allowed_base", return_value=repo.resolve())
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        up = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        seen = []
        try:
            with caplog.at_level(logging.WARNING, logger="doc_ingest.core.ingest_pipeline"):
                ingest_changed_or_file(
                    "docs/link.md",
                    is_target=lambda p: True,
                    changed=list,
                    collection="design",
                    source_label="d",
                    distill_fn=lambda t: seen.append(t) or "summary",
                    nothing_msg="none",
                )
        finally:
            _repo_info.cache_clear()
        assert seen == []
        up.assert_not_called()
        assert "skipping" in caplog.text


class TestExplicitFileDotDot:
    """#473: --file の .. を字句的に畳むと、symlink 経由の実際の読み先とずれて判定を迂回した。"""

    def test_dotdot_through_a_symlinked_dir_is_rejected_and_nothing_is_read(
        self, mocker, tmp_path, monkeypatch, caplog
    ):
        import logging

        from doc_ingest.core.doc_key import _repo_info
        from doc_ingest.core.ingest_pipeline import ingest_changed_or_file

        _repo_info.cache_clear()
        repo = tmp_path / "repo"
        (repo / "docs").mkdir(parents=True)
        (repo / ".git").mkdir()
        (repo / "docs" / "plain.md").write_text("## Plain\n" + "repo content " * 40)
        other = repo / "other"
        (other / "sub").mkdir(parents=True)
        (other / "docs").mkdir()
        (other / "docs" / "plain.md").write_text("## Other\n" + "other content " * 40)
        (repo / "linked").symlink_to(other / "sub")
        monkeypatch.chdir(repo)
        mocker.patch("doc_ingest.core.path_guard._allowed_base", return_value=repo.resolve())
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        up = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        seen = []
        try:
            with caplog.at_level(logging.WARNING, logger="doc_ingest.core.ingest_pipeline"):
                result = ingest_changed_or_file(
                    "linked/../docs/plain.md",
                    is_target=lambda p: True,
                    changed=list,
                    collection="design",
                    source_label="d",
                    distill_fn=lambda t: seen.append(t) or "summary",
                    nothing_msg="none",
                )
        finally:
            _repo_info.cache_clear()
        assert result.files_failed == 1
        assert seen == []
        up.assert_not_called()
        assert "skipping" in caplog.text and ".." in caplog.text


class TestTargetRelative:
    """#451: _target_relative の3経路 (git ルート相対 / allowed base 相対 / 無変更) を直接検証する。"""

    @staticmethod
    def _call(file, monkeypatch, cwd, base=None):
        from doc_ingest.core.ingest_pipeline import _target_relative

        monkeypatch.chdir(cwd)
        # base 未指定でも cwd へ落ちて結果が cwd に依存しないよう、常に明示する
        override_settings(doc_ingest_base_dir=str(base if base is not None else cwd))
        return _target_relative(str(file))

    def test_nested_repo_gives_path_relative_to_git_root_not_to_base(self, tmp_path, monkeypatch):
        # base (tmp_path) の下に入れ子のリポがある: git ルートが先に効く (順序依存)
        repo = tmp_path / "outer" / "repo"
        (repo / "docs").mkdir(parents=True)
        (repo / ".git").mkdir()
        got = self._call(repo / "docs" / "a.md", monkeypatch, tmp_path, base=tmp_path)
        assert got == Path("docs/a.md")

    def test_git_file_of_a_worktree_counts_as_a_repo_root(self, tmp_path, monkeypatch):
        wt = tmp_path / "outer" / "wt"
        (wt / "docs").mkdir(parents=True)
        (wt / ".git").write_text("gitdir: /nonexistent/gitdir\n")
        got = self._call(wt / "docs" / "a.md", monkeypatch, tmp_path, base=tmp_path)
        assert got == Path("docs/a.md")

    def test_dangling_git_symlink_still_counts_as_a_repo_root(self, tmp_path, monkeypatch):
        # exists() なら偽、lexists() なら真になる .git
        repo = tmp_path / "outer" / "repo"
        (repo / "docs").mkdir(parents=True)
        (repo / ".git").symlink_to(tmp_path / "missing")
        got = self._call(repo / "docs" / "a.md", monkeypatch, tmp_path, base=tmp_path)
        assert got == Path("docs/a.md")

    def test_outside_git_is_relative_to_allowed_base(self, tmp_path, monkeypatch):
        base = tmp_path / "base"
        (base / "notes").mkdir(parents=True)
        got = self._call(base / "notes" / "n.md", monkeypatch, tmp_path, base=base)
        assert got == Path("notes/n.md")

    def test_outside_git_and_base_is_returned_unchanged(self, tmp_path, monkeypatch):
        base = tmp_path / "base"
        other = tmp_path / "other"
        base.mkdir()
        other.mkdir()
        # 絶対パスはそのまま、相対パスも字面のまま (cwd は base の外)
        assert self._call(other / "x.md", monkeypatch, other, base=base) == other / "x.md"
        assert self._call("x.md", monkeypatch, other, base=base) == Path("x.md")

    def test_symlink_is_judged_lexically_not_resolved(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        (repo / "docs").mkdir(parents=True)
        (repo / ".git").mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "real.md").write_text("x")
        (repo / "docs" / "link.md").symlink_to(outside / "real.md")
        # 辿れば repo の外だが、字面のまま repo 相対になる
        got = self._call(repo / "docs" / "link.md", monkeypatch, repo, base=repo)
        assert got == Path("docs/link.md")

    @staticmethod
    def _targets(rel):
        from doc_ingest.ingest.design_docs import _is_design_doc
        from doc_ingest.ingest.notes import _is_note

        return _is_note(rel), _is_design_doc(rel)

    @pytest.mark.parametrize(
        ("link", "file"),
        [
            ("vault/10-projects/foo", "vault/10-projects/foo/X.md"),  # A
            ("repo/linked", "repo/linked/docs/a.md"),  # B
            ("repo/linked", "repo/linked/10-projects/x.md"),  # B2
            ("vault/linked", "vault/linked/10-projects/x.md"),  # C
        ],
    )
    def test_path_below_a_directory_symlink_is_no_target(self, tmp_path, monkeypatch, link, file):
        # #462: link -> other (.git を持つ別リポ)。フックはリンク自体しか挙げないので、
        # 辿った先のパスは notes・design のどちらの is_target も通してはならない
        other = tmp_path / "other"
        for d in ("docs", "10-projects"):
            (other / d).mkdir(parents=True)
        (other / ".git").mkdir()
        for top in ("repo", "vault"):
            (tmp_path / top / ".git").mkdir(parents=True)
        (tmp_path / link).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / link).symlink_to(other, target_is_directory=True)
        top = tmp_path / file.split("/")[0]
        got = self._call(tmp_path / file, monkeypatch, top, base=top)
        assert self._targets(got) == (False, False)

    def test_plain_paths_and_symlinked_repo_root_still_match(self, tmp_path, monkeypatch):
        real = tmp_path / "real"
        for d in ("docs", "10-projects"):
            (real / d).mkdir(parents=True)
        (real / ".git").mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)
        for root in (real, alias):
            got = self._call(root / "docs" / "a.md", monkeypatch, tmp_path, base=tmp_path)
            assert self._targets(got)[1] is True
            got = self._call(root / "10-projects" / "x.md", monkeypatch, tmp_path, base=tmp_path)
            assert self._targets(got)[0] is True

    def test_repo_root_reached_only_through_a_symlink_is_still_used(self, tmp_path, monkeypatch):
        real = tmp_path / "real"
        (real / "docs").mkdir(parents=True)
        (real / ".git").mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)
        got = self._call(alias / "docs" / "a.md", monkeypatch, tmp_path, base=tmp_path)
        assert got == Path("docs/a.md")

    def test_link_to_another_repo_is_accepted_only_without_an_outer_repo(
        self, tmp_path, monkeypatch
    ):
        # #473 の現状固定: base 配下に lk -> 他リポ があるだけなら、lk 側の .git をルートにして
        # 通る (#466 の設計: ルート自身が symlink でも罰しない)。外側に実体のリポがあれば拒否
        other = tmp_path / "other"
        (other / "docs").mkdir(parents=True)
        (other / ".git").mkdir()
        base = tmp_path / "base"
        base.mkdir()
        (base / "lk").symlink_to(other, target_is_directory=True)
        got = self._call(base / "lk" / "docs" / "a.md", monkeypatch, base, base=base)
        assert got == Path("docs/a.md")
        assert self._targets(got)[1] is True

        (base / ".git").mkdir()
        got = self._call(base / "lk" / "docs" / "a.md", monkeypatch, base, base=base)
        assert self._targets(got) == (False, False)
