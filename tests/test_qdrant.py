"""Tests for doc_ingest/core/qdrant.py embed batching, retry, and auth handling."""

import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

import doc_ingest.core.qdrant as q
from doc_ingest.core.config import get_settings
from tests.conftest import override_settings


@pytest.fixture(autouse=True)
def _pin_qdrant_settings():
    override_settings(qdrant_url="http://localhost:6333", qdrant_api_key=None)


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch):
    """#281: このファイルのテストは実ネットワーク (localhost:6333 含む) に出ない。
    ソケット接続が発生したら失敗させる。"""

    def _blocked(self, *args, **kwargs):
        pytest.fail(f"network access is forbidden in test_qdrant.py: connect{args}")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)


@pytest.fixture(autouse=True)
def _reset_indexed_collections(monkeypatch):
    """#508: 「index 確認済み」のキャッシュをテスト間で持ち越さない。"""
    monkeypatch.setattr(q, "_indexed_collections", set())


def test_payload_values_filters_by_payload_match(monkeypatch):
    """#508: must を渡すと scroll にその条件の filter が付く (他ツールの point を拾わない)。"""
    monkeypatch.setattr(q, "_known_collections", {"col"})
    mock_client = MagicMock()
    mock_client.scroll.return_value = ([SimpleNamespace(payload={"k": "v"})], None)
    monkeypatch.setattr(q, "_client", mock_client)

    assert q.payload_values("col", "k", must={"source": "external-api"}) == {"v"}

    filt = mock_client.scroll.call_args.kwargs["scroll_filter"]
    assert filt.must[0].key == "source"
    assert filt.must[0].match.value == "external-api"


def test_qdrant_api_key_none_when_unset(monkeypatch):
    """QDRANT_API_KEY resolves to None when env var is absent or empty."""
    override_settings(qdrant_api_key=None)
    assert get_settings().qdrant_api_key is None


# ---------------------------------------------------------------------------
# Tests for #21: primary→fallback routing
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tests for #81: thread-safe client() singleton and _collection_exists cache
# ---------------------------------------------------------------------------


def test_client_singleton_threadsafe(monkeypatch):
    """Concurrent calls to client() must produce exactly one QdrantClient."""
    monkeypatch.setattr(q, "_client", None)

    created = []

    class FakeQdrantClient:
        """#281: 本物の QdrantClient は生成時にサーバーへ接続するので使わない。"""

        def __init__(self, *args, **kwargs):
            time.sleep(0.05)  # simulate slow network handshake
            created.append(self)

    monkeypatch.setattr(q, "QdrantClient", FakeQdrantClient)

    results = []

    def call_client():
        results.append(q.client())

    threads = [threading.Thread(target=call_client) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len({id(r) for r in results}) == 1
    assert len(created) == 1


def test_ensure_collection_calls_get_collections_once(monkeypatch):
    """ensure_collection() fetches get_collections at most once for a known name."""
    monkeypatch.setattr(q, "_known_collections", set())

    mock_col = MagicMock()
    mock_col.name = "test-col"

    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = [mock_col]
    monkeypatch.setattr(q, "_client", mock_client)

    q.ensure_collection("test-col")
    assert mock_client.get_collections.call_count == 1
    assert mock_client.create_collection.call_count == 0

    q.ensure_collection("test-col")
    assert mock_client.get_collections.call_count == 1


def test_collection_exists_uses_cache(monkeypatch):
    """_collection_exists() skips network call when collection is cached."""
    monkeypatch.setattr(q, "_known_collections", {"cached-col"})
    mock_client = MagicMock()
    monkeypatch.setattr(q, "_client", mock_client)

    assert q._collection_exists("cached-col") is True
    mock_client.get_collections.assert_not_called()


def test_collection_exists_cache_miss_fetches_remote(monkeypatch):
    """_collection_exists() fetches from Qdrant on cache miss."""
    monkeypatch.setattr(q, "_known_collections", set())

    mock_col = MagicMock()
    mock_col.name = "remote-col"
    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = [mock_col]
    monkeypatch.setattr(q, "_client", mock_client)

    assert q._collection_exists("remote-col") is True
    mock_client.get_collections.assert_called_once()

    assert q._collection_exists("remote-col") is True
    mock_client.get_collections.assert_called_once()


def test_ensure_collection_creates_datetime_index(monkeypatch):
    """ensure_collection() creates ingested_at datetime index on new collections."""
    from qdrant_client.models import PayloadSchemaType

    monkeypatch.setattr(q, "_known_collections", set())

    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []
    monkeypatch.setattr(q, "_client", mock_client)

    q.ensure_collection("new-col")

    mock_client.create_collection.assert_called_once()
    mock_client.create_payload_index.assert_called_once_with(
        "new-col", "ingested_at", field_schema=PayloadSchemaType.DATETIME
    )


def test_ensure_collection_retries_index_on_existing(monkeypatch):
    """既存 collection でも index 作成を (冪等に) 試す。作成直後の index 失敗を救う (#493)。"""
    monkeypatch.setattr(q, "_known_collections", set())

    mock_col = MagicMock()
    mock_col.name = "existing-col"
    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = [mock_col]
    mock_client.create_payload_index.side_effect = RuntimeError("index boom")
    monkeypatch.setattr(q, "_client", mock_client)

    q.ensure_collection("existing-col")  # index の失敗は警告のみ

    mock_client.create_collection.assert_not_called()
    mock_client.create_payload_index.assert_called_once()


def test_ensure_collection_index_failure_after_create_is_retried_next_time(monkeypatch):
    """create_collection 成功後に index が失敗 → 例外。次回 (既存扱い) で index を作り直す (#493)。"""
    monkeypatch.setattr(q, "_known_collections", set())

    created: list[str] = []
    mock_client = MagicMock()
    mock_client.get_collections.side_effect = lambda: MagicMock(
        collections=[SimpleNamespace(name=n) for n in created]
    )
    mock_client.create_collection.side_effect = lambda name, **kw: created.append(name)
    mock_client.create_payload_index.side_effect = [RuntimeError("500"), None]
    monkeypatch.setattr(q, "_client", mock_client)

    with pytest.raises(RuntimeError):
        q.ensure_collection("half-col")
    assert "half-col" not in q._known_collections

    monkeypatch.setattr(q, "_known_collections", set())  # 次のプロセス
    q.ensure_collection("half-col")

    assert mock_client.create_collection.call_count == 1
    assert mock_client.create_payload_index.call_count == 2


def test_replace_points_creates_missing_index_on_existing_collection(monkeypatch):
    """#508: replace_points は先に ids_by_payload で collection 名をキャッシュに入れる。
    それでも続く upsert の ensure_collection で、index の無い既存 collection に index が作られる。"""
    from qdrant_client.models import PayloadSchemaType

    monkeypatch.setattr(q, "_known_collections", set())
    monkeypatch.setattr(q, "embed", lambda texts, **kw: [[0.1] * 768 for _ in texts])
    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = [SimpleNamespace(name="half-col")]
    mock_client.scroll.return_value = ([], None)
    monkeypatch.setattr(q, "_client", mock_client)

    q.replace_points("half-col", "source_url", "u", [{"id": 1, "text": "x"}])

    mock_client.create_collection.assert_not_called()
    mock_client.create_payload_index.assert_called_once_with(
        "half-col", "ingested_at", field_schema=PayloadSchemaType.DATETIME
    )
    mock_client.upsert.assert_called_once()


def test_ensure_collection_409_race_is_idempotent(monkeypatch):
    """A concurrent process creating the same collection first (#150) must
    not crash ensure_collection() — a 409 from create_collection() is
    treated as success, and the name still gets cached."""
    from qdrant_client.http.exceptions import UnexpectedResponse

    monkeypatch.setattr(q, "_known_collections", set())

    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []
    mock_client.create_collection.side_effect = UnexpectedResponse(
        409, "Conflict", b"already exists", httpx.Headers({})
    )
    monkeypatch.setattr(q, "_client", mock_client)

    q.ensure_collection("racy-col")  # must not raise

    assert "racy-col" in q._known_collections
    mock_client.create_payload_index.assert_called_once()  # 冪等なので 409 でも試す (#493)


def test_ensure_collection_non_409_error_propagates(monkeypatch):
    """A create_collection() failure that isn't a same-name race (e.g. a
    genuine server error) must still surface, not be silently swallowed."""
    from qdrant_client.http.exceptions import UnexpectedResponse

    monkeypatch.setattr(q, "_known_collections", set())

    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []
    mock_client.create_collection.side_effect = UnexpectedResponse(
        500, "Internal Server Error", b"boom", httpx.Headers({})
    )
    monkeypatch.setattr(q, "_client", mock_client)

    with pytest.raises(UnexpectedResponse):
        q.ensure_collection("broken-col")

    assert "broken-col" not in q._known_collections


# ---------------------------------------------------------------------------
# Tests for #91: list_collections uses order_by+limit=1
# ---------------------------------------------------------------------------


def test_list_collections_uses_order_by_limit_1(monkeypatch):
    """list_collections must use order_by desc + limit=1, not scroll(limit=50)."""
    from types import SimpleNamespace

    from qdrant_client.models import OrderBy

    mock_client = MagicMock()

    col = SimpleNamespace(name="test_col")
    mock_client.get_collections.return_value = SimpleNamespace(collections=[col])
    mock_client.get_collection.return_value = SimpleNamespace(points_count=3)

    latest_record = SimpleNamespace(payload={"ingested_at": "2024-06-01T12:00:00Z", "text": "hi"})
    mock_client.scroll.return_value = ([latest_record], None)

    monkeypatch.setattr(q, "_client", mock_client)

    result = q.list_collections()

    scroll_kwargs = mock_client.scroll.call_args.kwargs
    assert scroll_kwargs["limit"] == 1, f"expected limit=1, got {scroll_kwargs['limit']}"
    assert isinstance(scroll_kwargs["order_by"], OrderBy)
    assert scroll_kwargs["order_by"].key == "ingested_at"
    assert scroll_kwargs["order_by"].direction == "desc"

    assert len(result) == 1
    assert result[0]["name"] == "test_col"
    assert result[0]["points"] == 3
    assert result[0]["last_ingested"] == "2024-06-01 12:00:00"


# ---------------------------------------------------------------------------
# Tests for #153: upsert/search/delete CRUD functions
# ---------------------------------------------------------------------------


class TestUpsert:
    def test_upsert_empty_points_does_not_touch_qdrant_or_the_embedder(self, monkeypatch):
        """#229: 空リスト (全チャンクの要約失敗など) は何もしない。Qdrant が空リストを受け付けるかは
        実機未確認なので送らない。embed も呼ばない。"""
        monkeypatch.setattr(q, "_known_collections", {"col"})
        monkeypatch.setattr(q, "embed", lambda texts, **kw: pytest.fail("embed must not be called"))
        mock_client = MagicMock()
        monkeypatch.setattr(q, "_client", mock_client)

        q.upsert("col", [])

        mock_client.upsert.assert_not_called()
        mock_client.get_collections.assert_not_called()

    def test_upsert_raises_instead_of_silently_dropping_points_on_a_short_embedding(
        self, monkeypatch
    ):
        """#229: ベクトルが入力より少ないとき、zip が後ろの point を黙って落としていた。"""
        monkeypatch.setattr(q, "_known_collections", {"col"})
        monkeypatch.setattr(q, "embed", lambda texts, **kw: [[0.1] * 768])  # 3 件に 1 件だけ
        mock_client = MagicMock()
        monkeypatch.setattr(q, "_client", mock_client)

        with pytest.raises(ValueError):
            q.upsert(
                "col",
                [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}, {"id": "c", "text": "z"}],
            )

        mock_client.upsert.assert_not_called()  # 部分的な保存もしない

    def test_upsert_builds_point_structs_without_id_in_payload(self, monkeypatch):
        """upsert() must pass id= separately and never leak 'id' back into payload."""
        from qdrant_client.models import PointStruct

        monkeypatch.setattr(q, "_known_collections", {"col"})
        monkeypatch.setattr(q, "embed", lambda texts, **kw: [[0.1] * 768])
        mock_client = MagicMock()
        monkeypatch.setattr(q, "_client", mock_client)

        q.upsert("col", [{"id": "abc123", "text": "hello", "tags": ["x"]}])

        _, kwargs = mock_client.upsert.call_args
        structs = kwargs["points"]
        assert len(structs) == 1
        point = structs[0]
        assert isinstance(point, PointStruct)
        assert point.id == "abc123"
        assert point.vector == [0.1] * 768
        assert point.payload == {"text": "hello", "tags": ["x"]}
        assert "id" not in point.payload


class TestSearch:
    def test_search_handles_none_payload(self, monkeypatch):
        """A hit with payload=None must not raise — falls back to {} via `or {}`."""
        from types import SimpleNamespace

        monkeypatch.setattr(q, "_known_collections", {"col"})
        monkeypatch.setattr(q, "embed", lambda texts, **kw: [[0.1] * 768])
        mock_client = MagicMock()
        hit = SimpleNamespace(score=0.987654, id="pt1", payload=None)
        mock_client.query_points.return_value = SimpleNamespace(points=[hit])
        monkeypatch.setattr(q, "_client", mock_client)

        results = q.search("col", "query text")

        assert results == [{"score": 0.9877, "id": "pt1"}]

    def test_search_merges_payload_into_result(self, monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr(q, "_known_collections", {"col"})
        monkeypatch.setattr(q, "embed", lambda texts, **kw: [[0.1] * 768])
        mock_client = MagicMock()
        hit = SimpleNamespace(score=0.5, id="pt2", payload={"text": "hi", "source": "x"})
        mock_client.query_points.return_value = SimpleNamespace(points=[hit])
        monkeypatch.setattr(q, "_client", mock_client)

        results = q.search("col", "query text")

        assert results == [{"score": 0.5, "id": "pt2", "text": "hi", "source": "x"}]

    def test_search_embeds_the_query_and_queries_with_that_vector(self, monkeypatch):
        """#155: ベクトルは doc_ingest.core.embedding.embed() から来る。クエリを embed し、その結果で検索する。"""
        from types import SimpleNamespace

        calls = []
        monkeypatch.setattr(q, "_known_collections", {"col"})
        monkeypatch.setattr(
            q, "embed", lambda texts, **kw: calls.append((texts, kw.get("mode"))) or [[0.25] * 768]
        )
        mock_client = MagicMock()
        mock_client.query_points.return_value = SimpleNamespace(points=[])
        monkeypatch.setattr(q, "_client", mock_client)

        q.search("col", "my query", limit=3)

        assert calls == [(["my query"], "search")]  # #222: クエリは query: で埋め込む
        kwargs = mock_client.query_points.call_args.kwargs
        assert kwargs["query"] == [0.25] * 768 and kwargs["limit"] == 3


class TestUpsertEmbedsAsDocuments:
    def test_upsert_embeds_with_index_mode(self, monkeypatch):
        """文書側は passage: (index)。検索クエリ側 (search) と取り違えない。"""
        calls = []
        monkeypatch.setattr(q, "_known_collections", {"col"})
        monkeypatch.setattr(
            q, "embed", lambda texts, **kw: calls.append(kw.get("mode", "index")) or [[0.1] * 768]
        )
        monkeypatch.setattr(q, "_client", MagicMock())
        q.upsert("col", [{"id": "a", "text": "hello"}])
        assert calls == ["index"]


class TestIdsByPayload:
    def test_noop_when_collection_does_not_exist(self, monkeypatch):
        monkeypatch.setattr(q, "_known_collections", set())
        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []
        monkeypatch.setattr(q, "_client", mock_client)

        assert q.ids_by_payload("missing-col", "source_url", "https://x") == []
        mock_client.scroll.assert_not_called()

    def test_single_page_under_limit(self, monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr(q, "_known_collections", {"col"})
        mock_client = MagicMock()
        records = [SimpleNamespace(id=f"id{i}") for i in range(3)]
        mock_client.scroll.return_value = (records, None)
        monkeypatch.setattr(q, "_client", mock_client)

        ids = q.ids_by_payload("col", "source_url", "https://x")

        assert ids == ["id0", "id1", "id2"]
        assert mock_client.scroll.call_count == 1

    def test_paginates_across_multiple_pages_over_256(self, monkeypatch):
        """A >256-hit result set must be paginated across scroll() calls, not
        silently truncated to the first page (regression guard for #153)."""
        from types import SimpleNamespace

        monkeypatch.setattr(q, "_known_collections", {"col"})
        mock_client = MagicMock()

        page1 = [SimpleNamespace(id=f"id{i}") for i in range(256)]
        page2 = [SimpleNamespace(id=f"id{i}") for i in range(256, 300)]
        mock_client.scroll.side_effect = [
            (page1, "page2-offset"),
            (page2, None),
        ]
        monkeypatch.setattr(q, "_client", mock_client)

        ids = q.ids_by_payload("col", "source_url", "https://x")

        assert len(ids) == 300
        assert ids[0] == "id0"
        assert ids[-1] == "id299"
        assert mock_client.scroll.call_count == 2
        # second call must pass the offset returned by the first
        second_call_kwargs = mock_client.scroll.call_args_list[1].kwargs
        assert second_call_kwargs["offset"] == "page2-offset"


class TestIdsByDoc:
    """#520: ids_by_doc が組み立てる Filter 自体を検証する (他テストは関数ごとモックしている)。"""

    @staticmethod
    def _scroll_filter(monkeypatch):
        monkeypatch.setattr(q, "_known_collections", {"col"})
        mock_client = MagicMock()
        mock_client.scroll.return_value = ([], None)
        monkeypatch.setattr(q, "_client", mock_client)
        q.ids_by_doc("col", "repo-1", "docs/a.md", "/abs/docs/a.md")
        return mock_client.scroll.call_args.kwargs["scroll_filter"]

    def test_filter_has_two_should_clauses_and_no_top_level_must(self, monkeypatch):
        filt = self._scroll_filter(monkeypatch)

        assert filt.must is None
        assert len(filt.should) == 2

    def test_first_clause_matches_repo_id_and_rel_path(self, monkeypatch):
        clause = self._scroll_filter(monkeypatch).should[0]

        assert clause.should is None
        assert [(c.key, c.match.value) for c in clause.must] == [
            ("repo_id", "repo-1"),
            ("rel_path", "docs/a.md"),
        ]

    def test_second_clause_matches_legacy_file_path_with_empty_repo_id(self, monkeypatch):
        from qdrant_client.models import FieldCondition, IsEmptyCondition

        clause = self._scroll_filter(monkeypatch).should[1]

        assert clause.should is None
        file_conds = [c for c in clause.must if isinstance(c, FieldCondition)]
        empty_conds = [c for c in clause.must if isinstance(c, IsEmptyCondition)]
        assert len(clause.must) == 2
        assert [(c.key, c.match.value) for c in file_conds] == [("file_path", "/abs/docs/a.md")]
        assert [c.is_empty.key for c in empty_conds] == ["repo_id"]

    def test_noop_when_collection_does_not_exist(self, monkeypatch):
        monkeypatch.setattr(q, "_known_collections", set())
        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []
        monkeypatch.setattr(q, "_client", mock_client)

        assert q.ids_by_doc("missing-col", "repo-1", "a.md", "/abs/a.md") == []
        mock_client.scroll.assert_not_called()

    def test_paginates_across_multiple_pages_over_256(self, monkeypatch):
        monkeypatch.setattr(q, "_known_collections", {"col"})
        mock_client = MagicMock()
        page1 = [SimpleNamespace(id=f"id{i}") for i in range(256)]
        page2 = [SimpleNamespace(id=f"id{i}") for i in range(256, 300)]
        mock_client.scroll.side_effect = [(page1, "next-offset"), (page2, None)]
        monkeypatch.setattr(q, "_client", mock_client)

        ids = q.ids_by_doc("col", "repo-1", "a.md", "/abs/a.md")

        assert len(ids) == 300
        assert mock_client.scroll.call_count == 2
        assert mock_client.scroll.call_args_list[1].kwargs["offset"] == "next-offset"
        # 2 ページ目も同じ filter で引く
        first, second = (c.kwargs["scroll_filter"] for c in mock_client.scroll.call_args_list)
        assert first == second


class TestDeleteByIds:
    def test_empty_ids_is_early_return_noop(self, monkeypatch):
        mock_client = MagicMock()
        monkeypatch.setattr(q, "_client", mock_client)
        # No _collection_exists stubbing needed — empty ids returns before that check.

        q.delete_by_ids("col", [])

        mock_client.delete.assert_not_called()

    def test_noop_when_collection_does_not_exist(self, monkeypatch):
        monkeypatch.setattr(q, "_known_collections", set())
        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []
        monkeypatch.setattr(q, "_client", mock_client)

        q.delete_by_ids("missing-col", ["id1"])

        mock_client.delete.assert_not_called()

    def test_deletes_by_id_list_when_collection_exists(self, monkeypatch):
        monkeypatch.setattr(q, "_known_collections", {"col"})
        mock_client = MagicMock()
        monkeypatch.setattr(q, "_client", mock_client)

        q.delete_by_ids("col", ["id1", "id2"])

        mock_client.delete.assert_called_once_with(
            collection_name="col", points_selector=["id1", "id2"]
        )


# ---------------------------------------------------------------------------
# #154: retry semantics preserved after moving to doc_ingest.core.retry.with_retry
# ---------------------------------------------------------------------------


class TestListCollectionsIsolatesAFailingCollection:
    """#229: 共有 Qdrant には ingested_at の index が無いコレクションがあり、order_by が失敗しうる。
    1 件の失敗で一覧全体 (doc-ingest list) を落とさない。"""

    @staticmethod
    def _client(fail_for):
        from types import SimpleNamespace

        c = MagicMock()
        c.get_collections.return_value = SimpleNamespace(
            collections=[SimpleNamespace(name=n) for n in ("alpha", "sessions", "zeta")]
        )
        c.get_collection.side_effect = lambda name: SimpleNamespace(points_count=len(name))

        def scroll(collection_name, **kw):
            if collection_name in fail_for:
                raise RuntimeError("Bad request: Index required but not found for ingested_at")
            return ([SimpleNamespace(payload={"ingested_at": "2026-11-01T09:30:00+00:00"})], None)

        c.scroll.side_effect = scroll
        return c

    def test_other_collections_are_still_listed(self, monkeypatch):
        monkeypatch.setattr(q, "_client", self._client(fail_for={"sessions"}))
        rows = q.list_collections()
        assert [r["name"] for r in rows] == ["alpha", "sessions", "zeta"]
        by = {r["name"]: r for r in rows}
        assert by["alpha"]["last_ingested"] == "2026-11-01 09:30:00"
        assert by["zeta"]["last_ingested"] == "2026-11-01 09:30:00"

    def test_the_failing_collection_is_marked_not_hidden(self, monkeypatch):
        monkeypatch.setattr(q, "_client", self._client(fail_for={"sessions"}))
        by = {r["name"]: r for r in q.list_collections()}
        assert by["sessions"]["last_ingested"] == "?"  # 空 ("—") と区別する
        assert by["sessions"]["points"] == len("sessions")  # 件数は取れている

    def test_the_failure_is_logged_with_the_collection_name(self, monkeypatch, caplog):
        import logging

        monkeypatch.setattr(q, "_client", self._client(fail_for={"sessions"}))
        with caplog.at_level(logging.WARNING, logger="doc_ingest.core.qdrant"):
            q.list_collections()
        assert "sessions" in caplog.text and "RuntimeError" in caplog.text

    def test_a_keyboard_interrupt_is_not_swallowed(self, monkeypatch):
        c = self._client(fail_for=set())
        c.scroll.side_effect = KeyboardInterrupt
        monkeypatch.setattr(q, "_client", c)
        with pytest.raises(KeyboardInterrupt):
            q.list_collections()


class TestReplacePoints:
    """文書単位の置換の不変条件 (#57/#60/#85/#215): 旧ID取得 → upsert → 新集合に無い旧IDだけ削除。"""

    @staticmethod
    def _wire(mocker, old_ids):
        calls = mocker.Mock()
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", side_effect=lambda *a: old_ids)
        mocker.patch("doc_ingest.core.qdrant.upsert", side_effect=lambda *a: calls.upsert(*a))
        mocker.patch(
            "doc_ingest.core.qdrant.delete_by_ids", side_effect=lambda *a: calls.delete(*a)
        )
        return calls

    def test_upserts_first_then_deletes_only_stale_ids(self, mocker):
        calls = self._wire(mocker, [1, 2, 3])
        q.replace_points("c", "file_path", "a.md", [{"id": 2}, {"id": 4}])
        assert [c[0] for c in calls.mock_calls] == ["upsert", "delete"]
        calls.upsert.assert_called_once_with("c", [{"id": 2}, {"id": 4}])
        calls.delete.assert_called_once_with("c", [1, 3])

    def test_old_points_survive_when_upsert_fails(self, mocker):
        calls = self._wire(mocker, [1, 2])
        mocker.patch("doc_ingest.core.qdrant.upsert", side_effect=RuntimeError("embed down"))
        with pytest.raises(RuntimeError):
            q.replace_points("c", "file_path", "a.md", [{"id": 9}])
        calls.delete.assert_not_called()

    def test_keep_extra_ids_are_not_deleted(self, mocker):
        calls = self._wire(mocker, [1, 2, 3])
        q.replace_points("c", "file_path", "a.md", [{"id": 1}], keep_extra_ids={2})
        calls.delete.assert_called_once_with("c", [3])

    def test_no_points_deletes_every_old_point_without_upsert(self, mocker):
        calls = self._wire(mocker, [1, 2])
        q.replace_points("c", "file_path", "a.md", [])
        calls.upsert.assert_not_called()
        calls.delete.assert_called_once_with("c", [1, 2])

    def test_nothing_stale_does_not_delete(self, mocker):
        calls = self._wire(mocker, [1])
        q.replace_points("c", "file_path", "a.md", [{"id": 1}])
        calls.delete.assert_not_called()


class TestListCollectionsLastIngested:
    """#427: last_ingested の '—' (空) の生成元と日時の整形を core 層で固定する。"""

    @staticmethod
    def _client(scroll_return):
        c = MagicMock()
        c.get_collections.return_value = SimpleNamespace(collections=[SimpleNamespace(name="c1")])
        c.get_collection.return_value = SimpleNamespace(points_count=0)
        c.scroll.return_value = scroll_return
        return c

    @pytest.mark.parametrize(
        "scroll_return",
        [
            ([], None),
            ([SimpleNamespace(payload=None)], None),
            ([SimpleNamespace(payload={})], None),
            ([SimpleNamespace(payload={"ingested_at": ""})], None),
        ],
        ids=["no-records", "payload-none", "no-key", "empty-value"],
    )
    def test_empty_inputs_give_dash(self, monkeypatch, scroll_return):
        monkeypatch.setattr(q, "_client", self._client(scroll_return))
        assert q.list_collections()[0]["last_ingested"] == "—"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("2026-11-01T09:30:00Z", "2026-11-01 09:30:00"),
            ("2026-11-01T09:30:00.123456+00:00", "2026-11-01 09:30:00"),
            ("2026-11-01", "2026-11-01"),
            ("2026-11-01T09", "2026-11-01 09"),
            ("20261101", "20261101"),
        ],
    )
    def test_short_or_odd_timestamps_are_truncated_without_error(self, monkeypatch, raw, expected):
        rec = SimpleNamespace(payload={"ingested_at": raw})
        monkeypatch.setattr(q, "_client", self._client(([rec], None)))
        assert q.list_collections()[0]["last_ingested"] == expected
