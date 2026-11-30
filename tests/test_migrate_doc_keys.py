"""scripts/migrate_doc_keys.py: repo の無い (#216 以前の) point だけを消す。dry-run が既定。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client.models import FilterSelector, IsEmptyCondition

_spec = importlib.util.spec_from_file_location(
    "migrate_doc_keys", Path(__file__).parent.parent / "scripts" / "migrate_doc_keys.py"
)
mig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mig)


def _client(count=3):
    c = MagicMock()
    c.count.return_value = SimpleNamespace(count=count)
    c.scroll.return_value = (
        [SimpleNamespace(payload={"file_path": "CLAUDE.md"}) for _ in range(min(count, 2))],
        None,
    )
    return c


def test_dry_run_is_the_default_and_deletes_nothing():
    c = _client()
    assert mig.main([], client=c) == 0
    c.delete.assert_not_called()
    c.count.assert_called()


def test_apply_deletes_by_the_unmigrated_filter_in_both_collections():
    c = _client()
    mig.main(["--apply"], client=c)
    assert [k.kwargs["collection_name"] for k in c.delete.call_args_list] == ["design", "notes"]
    sel = c.delete.call_args.kwargs["points_selector"]
    assert isinstance(sel, FilterSelector)
    cond = sel.filter.must[0]
    assert isinstance(cond, IsEmptyCondition) and cond.is_empty.key == "repo"


def test_apply_skips_delete_when_nothing_is_unmigrated():
    c = _client(count=0)
    mig.main(["--apply"], client=c)
    c.delete.assert_not_called()


def test_more_than_ten_unmigrated_prints_the_remainder_line():
    c = _client(count=25)
    c.scroll.return_value = (
        [SimpleNamespace(payload={"file_path": f"f{i}.md"}) for i in range(10)],
        None,
    )
    lines = []
    assert mig.migrate(c, ["design"], apply=False, out=lines.append) == 25
    assert "[design] 未移行 25 件" in lines
    assert "    … ほか 15 件" in lines
    assert sum(1 for s in lines if s.startswith("    f")) == 10


def test_no_remainder_line_when_all_are_listed():
    lines = []
    mig.migrate(_client(count=2), ["design"], apply=False, out=lines.append)
    assert not any("ほか" in s for s in lines)


def test_dry_run_prints_notice_and_apply_does_not():
    dry, applied = [], []
    mig.migrate(_client(), ["design"], apply=False, out=dry.append)
    mig.migrate(_client(), ["design"], apply=True, out=applied.append)
    assert any("dry-run です" in s for s in dry)
    assert not any("dry-run です" in s for s in applied)
    assert "[design] 3 件を削除しました" in applied
    assert not any("削除しました" in s for s in dry)


def test_missing_collection_is_skipped_as_zero_and_others_continue():
    c = _client()
    c.collection_exists.side_effect = lambda name: name != "design"
    lines = []
    assert mig.migrate(c, ["design", "notes"], apply=True, out=lines.append) == 3
    assert "[design] コレクションが無いためスキップ (0 件)" in lines
    assert [k.kwargs["collection_name"] for k in c.delete.call_args_list] == ["notes"]
    assert [k.kwargs["collection_name"] for k in c.count.call_args_list] == ["notes"]


def test_only_design_and_notes_are_accepted():
    with pytest.raises(SystemExit):
        mig.main(["external-docs", "--apply"], client=_client())


def test_single_collection_can_be_selected():
    c = _client()
    mig.main(["notes", "--apply"], client=c)
    assert [k.kwargs["collection_name"] for k in c.delete.call_args_list] == ["notes"]
