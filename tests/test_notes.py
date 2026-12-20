"""Tests for doc_ingest/ingest/notes.py"""

from pathlib import Path

import pytest

from doc_ingest.core.ingest_pipeline import IngestResult
from doc_ingest.ingest.notes import _is_note
from tests.conftest import override_settings


class TestIsNote:
    @pytest.mark.parametrize(
        "path_str",
        [
            "10-projects/foo.md",
            "20-areas/bar/baz.md",
            "30-resources/x/y/z.md",
        ],
    )
    def test_markdown_in_note_dirs_is_note(self, path_str):
        assert _is_note(Path(path_str)) is True

    @pytest.mark.parametrize(
        "path_str",
        [
            "00-inbox/scratch.md",
            "90-daily/2024-01-01.md",
            "_templates/note.md",
        ],
    )
    def test_markdown_in_skip_dirs_is_not_note(self, path_str):
        assert _is_note(Path(path_str)) is False

    def test_non_markdown_in_note_dir_is_not_note(self):
        assert _is_note(Path("10-projects/notes.txt")) is False

    def test_markdown_outside_any_known_dir_is_not_note(self):
        assert _is_note(Path("40-other/file.md")) is False

    def test_bare_filename_no_parent_dir_is_not_note(self):
        assert _is_note(Path("README.md")) is False


class TestIngestNotesNoFiles:
    def test_no_changed_files_logs_and_skips(self, mocker, caplog):
        import logging

        mocker.patch("doc_ingest.ingest.notes._changed_files", return_value=[])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc1234")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.notes import ingest_notes

        with caplog.at_level(logging.DEBUG, logger="doc_ingest.core.ingest_pipeline"):
            ingest_notes()

        assert "no curated notes changed" in caplog.text
        mock_upsert.assert_not_called()


class TestIngestNotesFileArg:
    def test_nonexistent_explicit_file_is_a_failure_and_keeps_its_points(self, mocker, tmp_path):
        """#492: 明示指定の不存在は削除とみなさない (別ブランチの worktree で point が消える)。
        削除の追従はフック (changed_files) 経由だけ (#217)。"""
        missing = tmp_path / "10-projects" / "ghost.md"  # never created
        override_settings(doc_ingest_base_dir=str(tmp_path))  # 判定は base 相対で行う (#360)
        mocker.patch("doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=missing)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=["p1", "p2"])
        mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        from doc_ingest.ingest.notes import ingest_notes

        result = ingest_notes(file=str(missing))

        assert result.files_failed == 1
        mock_upsert.assert_not_called()
        mock_delete.assert_not_called()

    def test_hook_path_that_no_longer_exists_still_removes_its_points(self, mocker, tmp_path):
        """#217: フック (changed) 経由の不存在パスは従来どおり削除として point を消す。"""
        missing = tmp_path / "10-projects" / "ghost.md"
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=["p1"])
        mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        from doc_ingest.core.ingest_pipeline import ingest_changed_or_file
        from doc_ingest.ingest.notes import COLLECTION

        ingest_changed_or_file(
            None,
            is_target=lambda p: True,
            changed=lambda: [missing],
            collection=COLLECTION,
            source_label="s",
            distill_fn=str,
            nothing_msg="n",
        )
        mock_delete.assert_called_once_with("notes", ["p1"])

    def test_explicit_dangling_symlink_still_removes_its_own_points(self, mocker, tmp_path):
        """#296/#352: symlink は明示指定でも従来どおり symlink 自身の point を消す。"""
        (tmp_path / "10-projects").mkdir()
        link = tmp_path / "10-projects" / "gone.md"
        link.symlink_to(tmp_path / "10-projects" / "missing-target.md")
        override_settings(doc_ingest_base_dir=str(tmp_path))
        mocker.patch("doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=link)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=["p1"])
        mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        from doc_ingest.ingest.notes import ingest_notes

        result = ingest_notes(file=str(link))

        assert result.files_failed == 0
        mock_delete.assert_called_once_with("notes", ["p1"])

    def test_nonexistent_file_without_points_deletes_nothing(self, mocker, tmp_path):
        missing = tmp_path / "10-projects" / "ghost.md"
        mocker.patch("doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=missing)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        from doc_ingest.ingest.notes import ingest_notes

        ingest_notes(file=str(missing))

        mock_delete.assert_not_called()

    def test_existing_explicit_file_is_ingested(self, mocker, tmp_path):
        note = tmp_path / "10-projects" / "real.md"
        note.parent.mkdir(parents=True)
        note.write_text("## Section\n" + "content " * 20)
        override_settings(doc_ingest_base_dir=str(tmp_path))  # 判定は base 相対で行う (#360)

        mocker.patch("doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=note)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.ingest.notes.distill_text", return_value="distilled")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.notes import ingest_notes

        ingest_notes(file=str(note))

        mock_upsert.assert_called_once()
        points = mock_upsert.call_args[0][1]
        assert len(points) > 0
        assert points[0]["file_path"] == str(note)
        assert points[0]["source"] == "obsidian-note"


class TestIngestNotesStaleCleanup:
    def test_stale_ids_not_in_new_points_are_deleted(self, mocker, tmp_path):
        note = tmp_path / "10-projects" / "shrink.md"
        note.parent.mkdir(parents=True)
        note.write_text("## Section\nshort content")  # → 1 chunk now

        stale_id = "stale-id-from-before"
        mocker.patch("doc_ingest.ingest.notes._changed_files", return_value=[note])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[stale_id])
        mocker.patch("doc_ingest.ingest.notes.distill_text", return_value="distilled")
        mocker.patch("doc_ingest.core.qdrant.upsert")
        mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        from doc_ingest.ingest.notes import ingest_notes

        ingest_notes()

        mock_delete.assert_called_once()
        deleted_ids = mock_delete.call_args[0][1]
        assert stale_id in deleted_ids

    def test_no_stale_ids_skips_delete(self, mocker, tmp_path):
        note = tmp_path / "10-projects" / "stable.md"
        note.parent.mkdir(parents=True)
        note.write_text("## Section\nsome content")

        mocker.patch("doc_ingest.ingest.notes._changed_files", return_value=[note])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.ingest.notes.distill_text", return_value="distilled")
        mocker.patch("doc_ingest.core.qdrant.upsert")
        mock_delete = mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        from doc_ingest.ingest.notes import ingest_notes

        ingest_notes()

        mock_delete.assert_not_called()


class TestIngestNotesParallelDistillOrder:
    def test_distilled_order_matches_chunk_order(self, mocker, tmp_path):
        """ThreadPoolExecutor.map preserves input order regardless of which
        worker finishes first — verify chunk_index/section stay aligned with
        their own distilled text, not shuffled by concurrency."""
        note = tmp_path / "10-projects" / "multi.md"
        note.parent.mkdir(parents=True)
        # Two sections → two chunks, each big enough to survive chunk_markdown.
        note.write_text("## First\n" + "alpha " * 60 + "\n\n## Second\n" + "beta " * 60)

        mocker.patch("doc_ingest.ingest.notes._changed_files", return_value=[note])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        # Distill deterministically based on input content so we can verify
        # each output landed on the chunk it actually came from.
        def fake_distill(text, purpose, **kwargs):
            return f"summary-of[{text[:5]}]"

        mocker.patch("doc_ingest.ingest.notes.distill_text", side_effect=fake_distill)

        from doc_ingest.ingest.notes import ingest_notes

        ingest_notes()

        mock_upsert.assert_called_once()
        points = mock_upsert.call_args[0][1]
        assert len(points) == 2
        # chunk_index must be strictly increasing in the emitted point order
        # (i.e. distilled text order tracks chunk order, not completion order).
        sections = [p["section"] for p in points]
        assert sections == ["First", "Second"]
        assert points[0]["text"] == "summary-of[First]"
        assert points[1]["text"] == "summary-of[Secon]"


class TestIngestNotesIsLocalOnly:
    def test_notes_are_distilled_with_local_only(self, mocker, tmp_path):
        """非公開ノートは Anthropic に送らない: distill_text は local_only=True で呼ばれる。"""
        note = tmp_path / "10-projects" / "private.md"
        note.parent.mkdir(parents=True)
        note.write_text("## Section\n" + "secret " * 30)
        mocker.patch("doc_ingest.ingest.notes._changed_files", return_value=[note])
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mock_distill = mocker.patch("doc_ingest.ingest.notes.distill_text", return_value="d")

        from doc_ingest.ingest.notes import ingest_notes

        ingest_notes()

        mock_distill.assert_called()
        assert all(c.kwargs.get("local_only") is True for c in mock_distill.call_args_list)


class TestExplicitFile:
    """#264: 手動実行の file 指定経路 (assert_safe_path 経由) の接続点を固定する。"""

    def test_file_goes_through_assert_safe_path_and_skips_changed_files(
        self, mocker, tmp_path, monkeypatch
    ):
        (tmp_path / "10-projects").mkdir()
        (tmp_path / "10-projects" / "a.md").write_text("x")  # 不存在の明示指定は失敗になる (#492)
        monkeypatch.chdir(tmp_path)
        override_settings(doc_ingest_base_dir=str(tmp_path))
        resolved = Path("/resolved/10-projects/a.md")
        safe = mocker.patch(
            "doc_ingest.core.ingest_pipeline.assert_safe_path", return_value=resolved
        )
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        changed = mocker.patch("doc_ingest.ingest.notes._changed_files")
        git_changed = mocker.patch("doc_ingest.core.ingest_pipeline.changed_files")
        ingest = mocker.patch("doc_ingest.core.ingest_pipeline.ingest_markdown_files")

        from doc_ingest.ingest.notes import COLLECTION, ingest_notes

        ingest_notes(file="10-projects/a.md")

        safe.assert_called_once_with("10-projects/a.md")
        changed.assert_not_called()
        git_changed.assert_not_called()
        # assert_safe_path は検証のみ。解決前のパスが渡る (#315)
        assert ingest.call_args.args[0] == [Path("10-projects/a.md")]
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
        distill = mocker.patch("doc_ingest.ingest.notes.distill_text")

        from doc_ingest.ingest.notes import ingest_notes

        with pytest.raises(PermissionError):
            ingest_notes(file="../outside.md")

        upsert.assert_not_called()
        delete.assert_not_called()
        distill.assert_not_called()

    @pytest.mark.parametrize(
        "rel", ["00-inbox/scratch.md", "90-daily/2026-01-01.md", "10-projects/memo.txt", "top.md"]
    )
    @pytest.mark.parametrize("absolute", [True, False])
    def test_file_outside_note_dirs_is_rejected_when_given_explicitly(
        self, mocker, tmp_path, monkeypatch, rel, absolute, caplog
    ):
        """#360: 明示指定でも NOTE_DIRS / .md の判定を通す。絶対パスでも vault 相対で判定する。"""
        from doc_ingest.ingest.notes import ingest_notes

        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("## Section\n" + "x" * 100)
        override_settings(doc_ingest_base_dir=str(tmp_path))
        monkeypatch.chdir(tmp_path)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        distill = mocker.patch("doc_ingest.ingest.notes.distill_text", return_value="distilled")

        failed = ingest_notes(file=str(target) if absolute else rel)

        assert failed == IngestResult(files_failed=1)
        mock_upsert.assert_not_called()
        distill.assert_not_called()
        assert "not a target of the" in caplog.text

    @pytest.mark.parametrize("absolute", [True, False])
    def test_file_inside_note_dirs_is_ingested_when_given_explicitly(
        self, mocker, tmp_path, monkeypatch, absolute
    ):
        from doc_ingest.ingest.notes import ingest_notes

        target = tmp_path / "10-projects" / "memo.md"
        target.parent.mkdir()
        target.write_text("## Section\n" + "x" * 100)
        override_settings(doc_ingest_base_dir=str(tmp_path))
        monkeypatch.chdir(tmp_path)
        mocker.patch("doc_ingest.core.ingest_pipeline.head_sha", return_value="abc")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")
        mocker.patch("doc_ingest.ingest.notes.distill_text", return_value="distilled")

        assert (
            ingest_notes(file=str(target) if absolute else "10-projects/memo.md") == IngestResult()
        )

        mock_upsert.assert_called_once()
        assert mock_upsert.call_args.args[0] == "notes"
