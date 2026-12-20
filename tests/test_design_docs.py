"""Tests for doc_ingest/ingest/design_docs.py"""

from pathlib import Path

import pytest

from doc_ingest.core.ingest_pipeline import IngestResult
from doc_ingest.ingest.design_docs import _changed_files
from tests.conftest import override_settings


@pytest.fixture
def git_changed(mocker):
    """Stub what doc_ingest.core.git.changed_files returns, as seen by doc_ingest.core.ingest_pipeline."""

    def _set(paths):
        return mocker.patch(
            "doc_ingest.core.ingest_pipeline.changed_files", return_value=[Path(p) for p in paths]
        )

    return _set


class TestChangedFiles:
    @pytest.mark.parametrize(
        "path",
        [
            "CLAUDE.md",
            "AGENTS.md",
            "docs/a.md",
            "adr/0001.md",
            "ADR/0001.md",
            # Path.match matches from the right, so nested dirs still count.
            "pkg/CLAUDE.md",
            "pkg/AGENTS.md",
            "sub/docs/a.md",
        ],
    )
    def test_design_docs_included(self, git_changed, path):
        git_changed([path])
        assert _changed_files() == [Path(path)]

    @pytest.mark.parametrize(
        "path",
        [
            "README.md",
            "src/main.go",
            "docs/a.txt",
            "CLAUDE.txt",
            "adr/0001.rst",
            "notes/a.md",
            # current spec: docs/*.md is one level only
            "docs/sub/a.md",
        ],
    )
    def test_non_design_docs_excluded(self, git_changed, path):
        git_changed([path])
        assert _changed_files() == []

    def test_mixed_input_keeps_only_design_docs_in_order(self, git_changed):
        git_changed(["src/main.go", "docs/a.md", "README.md", "ADR/0001.md"])
        assert _changed_files() == [Path("docs/a.md"), Path("ADR/0001.md")]

    def test_no_changes_returns_empty(self, git_changed):
        git_changed([])
        assert _changed_files() == []

    @pytest.fixture
    def in_tmp_repo(self, mocker, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        mocker.patch(
            "doc_ingest.core.ingest_pipeline.resolve_from_cwd", side_effect=lambda ps: list(ps)
        )
        return tmp_path

    def test_deleted_file_under_excluded_dir_is_kept_for_removal(self, git_changed, in_tmp_repo):
        """#428: 除外配下でも、削除された設計 doc は point を消すために通す。"""
        git_changed(["vendor/x/docs/a.md", "node_modules/p/CLAUDE.md"])
        assert _changed_files() == [Path("vendor/x/docs/a.md"), Path("node_modules/p/CLAUDE.md")]

    def test_existing_file_under_excluded_dir_is_still_skipped(self, git_changed, in_tmp_repo):
        (in_tmp_repo / "vendor/x/docs").mkdir(parents=True)
        (in_tmp_repo / "vendor/x/docs/a.md").write_text("# a")
        git_changed(["vendor/x/docs/a.md"])
        assert _changed_files() == []

    def test_deleted_non_design_file_under_excluded_dir_is_dropped(self, git_changed, in_tmp_repo):
        git_changed(["vendor/x/README.md", "vendor/x/main.go", "vendor/x/docs/sub/a.md"])
        assert _changed_files() == []

    def test_deleting_excluded_design_doc_removes_its_points(
        self, mocker, git_changed, in_tmp_repo
    ):
        git_changed(["vendor/x/docs/a.md"])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        replace = mocker.patch("doc_ingest.core.ingest_pipeline.replace_points")
        from doc_ingest.ingest.design_docs import ingest_design_docs

        ingest_design_docs()
        assert replace.call_count == 1
        args = replace.call_args.args
        assert args[1] == "file_path" and args[3] == []
        assert args[2].endswith("vendor/x/docs/a.md")


class TestIngestDesignDocs:
    def test_no_files_logs_message(self, mocker, caplog):
        mocker.patch("doc_ingest.ingest.design_docs._changed_files", return_value=[])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc1234")
        import logging

        from doc_ingest.ingest.design_docs import ingest_design_docs

        with caplog.at_level(logging.DEBUG, logger="doc_ingest.core.ingest_pipeline"):
            ingest_design_docs()
        assert "no design docs changed" in caplog.text

    def test_upsert_before_delete_and_stale_removed(self, mocker, tmp_path):
        md = tmp_path / "CLAUDE.md"
        md.write_text("## Section\n" + "x" * 100)

        old_id = 9999
        mocker.patch("doc_ingest.ingest.design_docs._changed_files", return_value=[md])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[old_id])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mock_delete_ids = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mocker.patch("doc_ingest.ingest.design_docs.distill_design_doc", return_value="distilled")

        from doc_ingest.ingest.design_docs import ingest_design_docs

        ingest_design_docs()

        mock_upsert.assert_called_once()
        # old_id is not in new points → should be deleted
        mock_delete_ids.assert_called_once()
        deleted = mock_delete_ids.call_args[0][1]
        assert old_id in deleted

    def test_no_stale_ids_skips_delete(self, mocker, tmp_path):
        md = tmp_path / "CLAUDE.md"
        md.write_text("## Section\n" + "x" * 100)

        mocker.patch("doc_ingest.ingest.design_docs._changed_files", return_value=[md])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mock_delete_ids = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mocker.patch("doc_ingest.ingest.design_docs.distill_design_doc", return_value="distilled")

        from doc_ingest.ingest.design_docs import ingest_design_docs

        ingest_design_docs()

        mock_upsert.assert_called_once()
        mock_delete_ids.assert_not_called()


class TestExplicitFile:
    """#264: 手動実行の file 指定経路 (assert_safe_path 経由) の接続点を固定する。"""

    def test_file_goes_through_assert_safe_path_and_skips_changed_files(
        self, mocker, tmp_path, monkeypatch
    ):
        (tmp_path / "rel").mkdir()
        (tmp_path / "rel" / "CLAUDE.md").write_text("x")  # 不存在の明示指定は失敗になる (#492)
        monkeypatch.chdir(tmp_path)
        resolved = Path("/resolved/CLAUDE.md")
        safe = mocker.patch(
            "doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=resolved
        )
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        changed = mocker.patch("doc_ingest.ingest.design_docs._changed_files")
        git_changed = mocker.patch("doc_ingest.core.ingest_pipeline.changed_files")
        ingest = mocker.patch("doc_ingest.core.ingest_pipeline.ingest_markdown_files")

        from doc_ingest.ingest.design_docs import COLLECTION, ingest_design_docs

        ingest_design_docs(file="rel/CLAUDE.md")

        safe.assert_called_once_with("rel/CLAUDE.md")
        changed.assert_not_called()
        git_changed.assert_not_called()
        # assert_safe_path は検証のみ。解決前のパスが渡る (#315)
        assert ingest.call_args.args[0] == [Path("rel/CLAUDE.md")]
        assert ingest.call_args.kwargs["collection"] == COLLECTION

    def test_path_outside_base_raises_before_any_write(self, mocker, tmp_path, monkeypatch):
        base = tmp_path / "base"
        base.mkdir()
        outside = tmp_path / "outside.md"
        outside.write_text("## S\n" + "x" * 100)
        override_settings(doc_ingest_base_dir=str(base))
        monkeypatch.chdir(base)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=["old"])
        distill = mocker.patch("doc_ingest.ingest.design_docs.distill_design_doc")

        from doc_ingest.ingest.design_docs import ingest_design_docs

        with pytest.raises(PermissionError):
            ingest_design_docs(file="../outside.md")

        upsert.assert_not_called()
        delete.assert_not_called()
        distill.assert_not_called()

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("docs/a.md", True),
            ("CLAUDE.md", True),
            ("sub/docs/a.md", True),
            ("pkg/CLAUDE.md", True),
            ("third_party/x/docs/a.md", False),
            ("node_modules/p/CLAUDE.md", False),
            ("vendor/x/AGENTS.md", False),
            ("pkg/.venv/lib/site-packages/y/docs/a.md", False),
        ],
    )
    def test_vendored_dirs_are_excluded(self, name, expected):
        """#394: ネストは許可するが、vendor 済み依存などの配下は設計文書にしない。"""
        from doc_ingest.ingest.design_docs import _is_design_doc

        assert _is_design_doc(Path(name)) is expected

    @pytest.mark.parametrize(
        "name",
        ["README.md", "notes.txt", "docs/spec/deep.md", "third_party/x/docs/a.md"],
    )
    def test_file_outside_design_patterns_is_rejected_when_given_explicitly(
        self, mocker, tmp_path, monkeypatch, name, caplog
    ):
        """#360: 明示指定でも DESIGN_PATTERNS / .md の判定を通す。外れたら何も書かず失敗として数える。"""
        from doc_ingest.ingest.design_docs import _is_design_doc, ingest_design_docs

        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("## Section\n" + "x" * 100)
        override_settings(doc_ingest_base_dir=str(tmp_path))
        monkeypatch.chdir(tmp_path)
        assert _is_design_doc(Path(name)) is False
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        distill = mocker.patch(
            "doc_ingest.ingest.design_docs.distill_design_doc", return_value="distilled"
        )

        failed = ingest_design_docs(file=str(target))

        assert failed == IngestResult(files_failed=1)
        mock_upsert.assert_not_called()
        distill.assert_not_called()
        assert "not a target of the" in caplog.text

    @pytest.mark.parametrize("rel", ["CLAUDE.md", "docs/design.md", "adr/0001-x.md"])
    def test_file_inside_design_patterns_is_ingested_by_absolute_path(
        self, mocker, tmp_path, monkeypatch, rel
    ):
        from doc_ingest.ingest.design_docs import ingest_design_docs

        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("## Section\n" + "x" * 100)
        override_settings(doc_ingest_base_dir=str(tmp_path))
        monkeypatch.chdir(tmp_path)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.ingest.design_docs.distill_design_doc", return_value="distilled")

        assert ingest_design_docs(file=str(target)) == IngestResult()

        mock_upsert.assert_called_once()
        assert mock_upsert.call_args.args[0] == "design"
        assert mock_upsert.call_args.args[1][0]["source"] == "design-doc"
