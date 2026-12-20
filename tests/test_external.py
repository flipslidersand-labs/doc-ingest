"""Tests for doc_ingest/ingest/external.py"""

import json
import logging
from typing import ClassVar

import httpx
import pytest
import respx

from doc_ingest.core import qdrant
from doc_ingest.ingest.external import FetchResult, _apply_result, _Summary
from tests.conftest import override_settings

SOURCES = [
    {
        "url": "https://example.com/api",
        "type": "external-api",
        "check_interval": "weekly",
        "tags": ["test"],
        "last_etag": "",
        "last_synced": "",
    }
]


@pytest.fixture
def mock_sources(mocker, tmp_path):
    """Patch _load_sources / _save_sources to avoid touching the real yaml."""
    saved = []

    def fake_save(sources):
        saved.extend(sources)

    mocker.patch("doc_ingest.ingest.external._load_sources", return_value=list(SOURCES))
    mocker.patch("doc_ingest.ingest.external._save_sources", side_effect=fake_save)
    mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
    mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
    mocker.patch("doc_ingest.core.qdrant.upsert")
    return saved


class TestSyncExternal:
    @respx.mock
    def test_304_skips_ingest(self, mock_sources, mocker):
        respx.get("https://example.com/api").mock(return_value=httpx.Response(304))
        from doc_ingest.ingest.external import sync_external

        sync_external()

        qdrant.upsert.assert_not_called()

    @respx.mock
    def test_etag_match_304_is_skipped_not_failed(self, mocker):
        """#369: If-None-Match の 304 は failed (failed_at 付与) にならず skipped になる。"""
        import socket

        from doc_ingest.ingest.external import _fetch_source, sync_external

        mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("93.184.216.34", 0))],
        )
        route = respx.get("https://example.com/api").mock(return_value=httpx.Response(304))
        source = {**SOURCES[0], "last_etag": '"x"'}
        result = _fetch_source(source, force=False, now="n")
        assert result.status == "skipped"
        assert route.calls.last.request.headers["if-none-match"] == '"x"'

        # sync 全体でも failed_at が付かない
        synced = {**SOURCES[0], "last_etag": '"x"'}
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=[synced])
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.upsert")
        sync_external()
        assert "failed_at" not in synced

    @respx.mock
    def test_new_content_is_upserted(self, mock_sources, mocker, caplog):
        content = "## Section\n" + "x" * 200
        respx.get("https://example.com/api").mock(
            return_value=httpx.Response(200, text=content, headers={"etag": '"abc"'})
        )
        import logging

        from doc_ingest.ingest.external import sync_external

        with caplog.at_level(logging.INFO, logger="doc_ingest.ingest.external"):
            sync_external()

        qdrant.upsert.assert_called_once()
        assert "synced" in caplog.text

    @respx.mock
    def test_short_200_keeps_existing_points_and_etag(self, mock_sources, mocker):
        """#297: 短い 200 応答(チャンク0件)は skipped。既存 point を消さず ETag も更新しない。"""
        respx.get("https://example.com/api").mock(
            return_value=httpx.Response(200, text="## S\nok", headers={"etag": '"new"'})
        )
        replace = mocker.patch("doc_ingest.ingest.external.replace_points")
        from doc_ingest.ingest.external import sync_external

        sync_external()

        replace.assert_not_called()
        qdrant.upsert.assert_not_called()
        assert all(s.get("last_etag", "") != '"new"' for s in mock_sources)

    @respx.mock
    def test_dry_run_skips_upsert(self, mock_sources):
        respx.get("https://example.com/api").mock(
            return_value=httpx.Response(200, text="## S\n" + "y" * 200)
        )
        from doc_ingest.ingest.external import sync_external

        sync_external(dry_run=True)

        qdrant.upsert.assert_not_called()

    @respx.mock
    def test_retry_on_500(self, mock_sources, mocker, caplog):
        """500 response must trigger MAX_RETRIES attempts and log each retry."""
        respx.get("https://example.com/api").mock(return_value=httpx.Response(500))
        mocker.patch("time.sleep")  # avoid real waits
        import logging

        from doc_ingest.ingest.external import MAX_RETRIES, sync_external

        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            sync_external()
        attempts = respx.calls.call_count
        assert attempts == MAX_RETRIES, f"expected {MAX_RETRIES} HTTP attempts, got {attempts}"
        assert "retry" in caplog.text

    @respx.mock
    def test_render_true_fetches_via_jina(self, mocker):
        """render: true → fetch URL is prefixed with Jina Reader base."""
        render_source = [
            {
                "url": "https://example.com/js-only",
                "type": "external-api",
                "render": True,
                "check_interval": "weekly",
                "tags": ["test"],
                "last_etag": "",
                "last_synced": "",
            }
        ]
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=render_source)
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mocker.patch("doc_ingest.core.qdrant.upsert")

        jina_url = "https://r.jina.ai/https://example.com/js-only"
        respx.get(jina_url).mock(
            return_value=httpx.Response(200, text="## Rendered\n" + "content " * 50)
        )

        from doc_ingest.ingest.external import sync_external

        sync_external()

        qdrant.upsert.assert_called_once()

    @respx.mock
    def test_4xx_recorded_as_failed_and_continues(self, mock_sources, mocker, caplog):
        """4xx response is recorded in failed_urls and loop continues (does not raise)."""
        respx.get("https://example.com/api").mock(return_value=httpx.Response(403))
        import logging

        from doc_ingest.ingest.external import sync_external

        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            sync_external()
        assert "failed" in caplog.text
        assert "403" in caplog.text

        qdrant.upsert.assert_not_called()

    @respx.mock
    def test_discord_notify_called_on_sync(self, mock_sources, mocker):
        """Discord notify is called once after sync when webhook URL is set."""
        content = "## Section\n" + "x" * 200
        respx.get("https://example.com/api").mock(
            return_value=httpx.Response(200, text=content, headers={"etag": '"abc"'})
        )
        notify = mocker.patch("doc_ingest.ingest.external._notify_discord")
        override_settings(discord_webhook_url="https://discord.example/hook")
        from doc_ingest.ingest.external import sync_external

        sync_external()
        notify.assert_called_once()
        args = notify.call_args[0]
        assert args[0] == 1  # synced
        assert args[2] == []  # skipped
        assert args[3] == []  # failed

    @respx.mock
    def test_discord_not_called_on_dry_run(self, mock_sources, mocker):
        """Discord notify is NOT called during dry-run."""
        respx.get("https://example.com/api").mock(
            return_value=httpx.Response(200, text="## S\n" + "y" * 200)
        )
        notify = mocker.patch("doc_ingest.ingest.external._notify_discord")
        from doc_ingest.ingest.external import sync_external

        sync_external(dry_run=True)
        notify.assert_not_called()

    def test_save_sources_writes_state_only_atomically(self, tmp_path, monkeypatch):
        """_save_sources は実行状態だけを state ファイルへ原子的に書き、設定ファイルは触らない (#291)。"""
        from ruamel.yaml import YAML

        import doc_ingest.ingest.external as ext

        cfg = tmp_path / "external.yaml"
        cfg.write_text("- url: https://example.com\n  type: external-api\n")
        state = tmp_path / "external.state.yaml"
        monkeypatch.setattr(ext, "SOURCES_FILE", cfg)
        monkeypatch.setattr(ext, "STATE_FILE", state)

        ext._save_sources(
            [
                {
                    "url": "https://example.com",
                    "type": "external-api",
                    "last_etag": "e1",
                    "last_synced": "t1",
                }
            ]
        )

        assert cfg.read_text() == "- url: https://example.com\n  type: external-api\n"
        assert list(tmp_path.glob("*.tmp")) == []
        assert YAML().load(state.read_text()) == {
            "https://example.com": {"last_etag": "e1", "last_synced": "t1"}
        }

    def test_load_sources_overlays_state_and_drops_stale_failed_at(self, tmp_path, monkeypatch):
        """state があれば設定ファイル内の旧い状態キーより優先し、消えた failed_at を復活させない。"""
        import doc_ingest.ingest.external as ext

        cfg = tmp_path / "external.yaml"
        cfg.write_text(
            "- url: https://a.example\n  last_etag: old\n  last_synced: old\n  failed_at: old\n"
            "- url: https://b.example\n  last_synced: seed\n"
        )
        state = tmp_path / "external.state.yaml"
        state.write_text("https://a.example:\n  last_etag: new\n  last_synced: new\n")
        monkeypatch.setattr(ext, "SOURCES_FILE", cfg)
        monkeypatch.setattr(ext, "STATE_FILE", state)

        a, b = ext._load_sources()
        assert (a["last_etag"], a["last_synced"]) == ("new", "new")
        assert "failed_at" not in a
        assert b["last_synced"] == "seed"  # state に無い URL は設定ファイルの値を種として使う

    def test_load_sources_without_state_file_uses_config_values(self, tmp_path, monkeypatch):
        import doc_ingest.ingest.external as ext

        cfg = tmp_path / "external.yaml"
        cfg.write_text("- url: https://a.example\n  last_synced: seed\n")
        monkeypatch.setattr(ext, "SOURCES_FILE", cfg)
        monkeypatch.setattr(ext, "STATE_FILE", tmp_path / "missing.yaml")
        assert ext._load_sources()[0]["last_synced"] == "seed"

    @respx.mock
    def test_render_true_empty_body_skips(self, mocker, caplog):
        """render: true + empty Jina response → skip without upsert."""
        render_source = [
            {
                "url": "https://example.com/js-only",
                "type": "external-api",
                "render": True,
                "check_interval": "weekly",
                "tags": ["test"],
                "last_etag": "",
                "last_synced": "",
            }
        ]
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=render_source)
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mocker.patch("doc_ingest.core.qdrant.upsert")

        jina_url = "https://r.jina.ai/https://example.com/js-only"
        respx.get(jina_url).mock(return_value=httpx.Response(200, text="   "))

        import logging

        from doc_ingest.ingest.external import sync_external

        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            sync_external()

        qdrant.upsert.assert_not_called()
        assert "skipping" in caplog.text


class TestSyncExternalExceptionIsolation:
    """One source's exception must not stop the others (#144)."""

    TWO_SOURCES: ClassVar = [
        {
            "url": "https://example.com/broken",
            "type": "external-api",
            "check_interval": "weekly",
            "tags": ["test"],
            "last_etag": "",
            "last_synced": "",
        },
        {
            "url": "https://example.com/ok",
            "type": "external-api",
            "check_interval": "weekly",
            "tags": ["test"],
            "last_etag": "",
            "last_synced": "",
        },
    ]

    def test_phase1_fetch_exception_marks_source_failed_and_continues(self, mocker, caplog):
        """future.result() raising in the Phase 1 as_completed loop must be caught,
        the source marked failed, and the remaining sources still processed."""
        import logging

        mocker.patch(
            "doc_ingest.ingest.external._load_sources", return_value=list(self.TWO_SOURCES)
        )
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        mock_upsert = mocker.patch("doc_ingest.core.qdrant.upsert")

        def fake_fetch_source(source, force, now):
            if source["url"] == "https://example.com/broken":
                raise RuntimeError("boom")
            return FetchResult.ready(source["url"], source, "", [{"id": "x", "text": "ok"}])

        mocker.patch("doc_ingest.ingest.external._fetch_source", side_effect=fake_fetch_source)

        from doc_ingest.ingest.external import sync_external

        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            sync_external()

        # The broken source never reaches upsert; the ok source still does.
        mock_upsert.assert_called_once()
        assert "boom" in caplog.text or "RuntimeError" in caplog.text

    def test_phase2_upsert_exception_marks_source_failed_and_continues(self, mocker, caplog):
        """upsert() raising in the Phase 2 loop must be caught for that source,
        while the remaining sources are still written."""
        import logging

        mocker.patch(
            "doc_ingest.ingest.external._load_sources", return_value=list(self.TWO_SOURCES)
        )
        saved = []
        mocker.patch(
            "doc_ingest.ingest.external._save_sources", side_effect=lambda s: saved.extend(s)
        )
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")

        def fake_upsert(collection, points):
            if points and points[0]["source_url"] == "https://example.com/broken":
                raise RuntimeError("qdrant unavailable")

        mocker.patch("doc_ingest.core.qdrant.upsert", side_effect=fake_upsert)

        def fake_fetch_source(source, force, now):
            return FetchResult.ready(
                source["url"],
                source,
                "",
                [{"id": f"{source['url']}:0", "text": "content", "source_url": source["url"]}],
            )

        mocker.patch("doc_ingest.ingest.external._fetch_source", side_effect=fake_fetch_source)

        from doc_ingest.ingest.external import sync_external

        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            sync_external()

        assert "qdrant unavailable" in caplog.text or "RuntimeError" in caplog.text
        broken = next(s for s in saved if s["url"] == "https://example.com/broken")
        ok = next(s for s in saved if s["url"] == "https://example.com/ok")
        assert "failed_at" in broken
        assert "failed_at" not in ok
        assert ok["last_synced"]


class TestFetchWithRetry:
    """#154: _fetch_with_retry の再試行の意味(with_retry への移行後も維持)。"""

    def test_5xx_then_success_returns_response(self, mocker):
        sleep = mocker.patch("time.sleep")
        ok = httpx.Response(200, text="ok")
        mocker.patch("doc_ingest.ingest.external.safe_get", side_effect=[httpx.Response(503), ok])
        from doc_ingest.ingest.external import _fetch_with_retry

        assert _fetch_with_retry("https://example.com", {}) is ok
        sleep.assert_called_once_with(1)

    def test_4xx_is_returned_not_retried(self, mocker):
        sleep = mocker.patch("time.sleep")
        m = mocker.patch("doc_ingest.ingest.external.safe_get", return_value=httpx.Response(404))
        from doc_ingest.ingest.external import _fetch_with_retry

        assert _fetch_with_retry("https://example.com", {}).status_code == 404
        assert m.call_count == 1
        sleep.assert_not_called()

    def test_request_error_is_retried_then_succeeds(self, mocker):
        sleep = mocker.patch("time.sleep")
        ok = httpx.Response(200, text="ok")
        m = mocker.patch(
            "doc_ingest.ingest.external.safe_get", side_effect=[httpx.ConnectError("refused"), ok]
        )
        from doc_ingest.ingest.external import _fetch_with_retry

        assert _fetch_with_retry("https://example.com", {}) is ok
        assert m.call_count == 2
        sleep.assert_called_once_with(1)

    def test_all_attempts_fail_returns_none(self, mocker):
        sleep = mocker.patch("time.sleep")
        m = mocker.patch("doc_ingest.ingest.external.safe_get", return_value=httpx.Response(500))
        from doc_ingest.ingest.external import MAX_RETRIES, _fetch_with_retry

        assert _fetch_with_retry("https://example.com", {}) is None
        assert m.call_count == MAX_RETRIES
        assert sleep.call_count == MAX_RETRIES - 1

    def test_unsafe_redirect_returns_none_without_retry(self, mocker):
        from doc_ingest.core.url_guard import UnsafeURLError

        sleep = mocker.patch("time.sleep")
        m = mocker.patch(
            "doc_ingest.ingest.external.safe_get", side_effect=UnsafeURLError("private ip")
        )
        from doc_ingest.ingest.external import _fetch_with_retry

        assert _fetch_with_retry("https://example.com", {}) is None
        assert m.call_count == 1
        sleep.assert_not_called()


class TestExternalChunkLimit:
    """#211: 生チャンクを埋め込む external-docs は e5 の 512 token に収まる上限で分割する。"""

    def _source_with_html(self, body):
        return [
            {
                "url": "https://example.com/big",
                "type": "external-api",
                "check_interval": "weekly",
                "tags": [],
                "last_etag": "",
                "last_synced": "",
            }
        ], body

    @respx.mock
    def test_chunks_are_split_with_the_external_limit(self, mocker):
        from doc_ingest.core.chunker import count_tokens
        from doc_ingest.ingest.external import EXTERNAL_MAX_SECTION_TOKENS

        sources, _ = self._source_with_html("")
        big = "## Section\n" + "\n\n".join(f"paragraph {i} " + "word " * 80 for i in range(12))
        respx.get("https://example.com/big").mock(
            return_value=httpx.Response(200, text=big, headers={"content-type": "text/markdown"})
        )
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=sources)
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        up = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.external import sync_external

        sync_external(force=True)

        points = up.call_args[0][1]
        assert len(points) > 1
        assert max(count_tokens(p["text"]) for p in points) <= EXTERNAL_MAX_SECTION_TOKENS

    @respx.mock
    def test_chunks_over_the_cap_are_truncated(self, mocker):
        """チャンク数の上限を超える本文は、先頭だけを upsert する (#224)。"""
        sources, _ = self._source_with_html("")
        big = "".join(f"## S{i}\n" + "word " * 30 + "\n" for i in range(8))
        respx.get("https://example.com/big").mock(
            return_value=httpx.Response(200, text=big, headers={"content-type": "text/markdown"})
        )
        override_settings(max_chunks_per_doc=3)
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=sources)
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        up = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.external import sync_external

        sync_external(force=True)

        assert len(up.call_args[0][1]) == 3

    def test_limit_is_below_the_default_chunker_limit(self):
        from doc_ingest.core.chunker import MAX_SECTION_TOKENS
        from doc_ingest.ingest.external import EXTERNAL_MAX_SECTION_TOKENS

        assert EXTERNAL_MAX_SECTION_TOKENS < MAX_SECTION_TOKENS


class TestWorkerErrorLogsAreRedacted:
    def test_an_exception_message_with_a_url_does_not_reach_the_log(self, mocker, caplog):
        """sync の Phase 1 で予期しない例外が出たとき、メッセージ中の URL (トークン付き) を伏せる。"""
        import logging

        import doc_ingest.ingest.external as ext

        sources = [{"url": "https://docs.example.com/x"}]
        mocker.patch.object(ext, "_load_sources", return_value=sources)
        mocker.patch.object(ext, "_save_sources")
        mocker.patch.object(
            ext,
            "_fetch_source",
            side_effect=RuntimeError("boom https://other.example/p?token=SECRET"),
        )
        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "SECRET" not in caplog.text and "boom <url>" in caplog.text

    def test_a_phase2_write_error_with_a_url_is_redacted_and_the_rest_continue(
        self, mocker, caplog
    ):
        """Phase 2 (Qdrant への書き込み) の例外のログ。メッセージ中の URL を伏せ、失敗として記録する。"""
        import logging

        import doc_ingest.ingest.external as ext

        source = {"url": "https://docs.example.com/x"}
        mocker.patch.object(ext, "_load_sources", return_value=[source])
        mocker.patch.object(ext, "_save_sources")
        ready = FetchResult.ready(source["url"], source, "e", [{"id": "p1", "text": "t"}])
        mocker.patch.object(ext, "_fetch_source", return_value=ready)
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch(
            "doc_ingest.core.qdrant.upsert",
            side_effect=RuntimeError("write failed at https://qdrant.internal/x?api-key=SECRET"),
        )
        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "SECRET" not in caplog.text and "write failed at <url>" in caplog.text
        assert "failed_at" in source  # 失敗として記録される

    def test_a_retry_debug_log_does_not_carry_a_url_from_the_error(self, mocker, caplog):
        """retry のデバッグログ (-v で出る)。httpx.RequestError のメッセージに URL が入っていても伏せる。"""
        import logging

        import httpx

        import doc_ingest.ingest.external as ext

        mocker.patch("time.sleep")
        mocker.patch.object(
            ext,
            "safe_get",
            side_effect=httpx.ConnectError("refused: https://h.example/p?token=SECRET"),
        )
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            assert ext._fetch_with_retry("https://h.example/p", {}) is None
        assert "SECRET" not in caplog.text and "refused: <url>" in caplog.text


class TestFailedResult:
    """#227: 同じ形の失敗結果を 4 か所に書いていたのを _failed に集約した。形を固定する。"""

    def test_shape(self):
        source = {"url": "https://example.com/x", "check_interval": "weekly"}
        assert FetchResult.failed("https://example.com/x", source) == FetchResult(
            "failed", "https://example.com/x", source, "", []
        )

    def test_factories_set_status_and_payload(self):
        s = {"url": "u"}
        assert FetchResult.skipped("u", s) == FetchResult("skipped", "u", s, "", [])
        assert FetchResult.ready("u", s, "e", [{"id": "p"}]) == FetchResult(
            "ready", "u", s, "e", [{"id": "p"}]
        )

    def test_each_call_gets_its_own_points_list(self):
        a, b = FetchResult.failed("u", {}), FetchResult.failed("u", {})
        a.points.append("x")
        assert b.points == []  # 共有された可変オブジェクトにしない

    def test_a_blocked_url_is_reported_failed_not_skipped(self, mocker):
        from doc_ingest.core.url_guard import UnsafeURLError
        from doc_ingest.ingest.external import _fetch_source

        mocker.patch(
            "doc_ingest.ingest.external.assert_safe_url", side_effect=UnsafeURLError("blocked")
        )
        result = _fetch_source({"url": "https://10.0.0.1/x"}, force=False, now="n")
        assert result.status == "failed" and result.points == []

    def test_dns_failure_is_retried_and_not_logged_as_blocked(self, mocker, caplog):
        """#420: getaddrinfo の gaierror は MAX_RETRIES 回リトライし、blocked とは書かない。"""
        import socket

        from doc_ingest.ingest.external import MAX_RETRIES, _fetch_source

        sleep = mocker.patch("time.sleep")
        gai = mocker.patch("socket.getaddrinfo", side_effect=socket.gaierror("Temporary failure"))
        with caplog.at_level("DEBUG", logger="doc_ingest.ingest.external"):
            result = _fetch_source({"url": "https://a.example/x?t=SECRET"}, force=False, now="n")
        assert result.status == "failed"
        assert gai.call_count == MAX_RETRIES
        assert sleep.call_count == MAX_RETRIES - 1
        assert "blocked" not in caplog.text
        assert "resolve failed" in caplog.text
        assert "SECRET" not in caplog.text

    def test_dns_failure_during_fetch_is_retried(self, mocker, caplog):
        from doc_ingest.core.url_guard import ResolveError
        from doc_ingest.ingest.external import MAX_RETRIES, _fetch_with_retry

        mocker.patch("time.sleep")
        m = mocker.patch(
            "doc_ingest.ingest.external.safe_get", side_effect=ResolveError("Cannot resolve")
        )
        with caplog.at_level("DEBUG", logger="doc_ingest.ingest.external"):
            assert _fetch_with_retry("https://example.com", {}) is None
        assert m.call_count == MAX_RETRIES
        assert "blocked" not in caplog.text

    def test_private_address_is_not_retried(self, mocker, caplog):
        import socket

        from doc_ingest.ingest.external import _fetch_source

        sleep = mocker.patch("time.sleep")
        gai = mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("10.0.0.1", 0))],
        )
        result = _fetch_source({"url": "https://a.example/x"}, force=False, now="n")
        assert result.status == "failed"
        assert gai.call_count == 1
        sleep.assert_not_called()
        assert "blocked" in caplog.text

    def test_an_exception_in_a_worker_is_reported_failed_and_the_rest_continue(self, mocker):
        """スレッド内の予期しない例外 (Phase 1 の隔離) も _failed で返る。"""
        import doc_ingest.ingest.external as ext

        sources = [{"url": "https://a.example/x"}, {"url": "https://b.example/x"}]
        mocker.patch.object(ext, "_load_sources", return_value=sources)
        mocker.patch.object(ext, "_save_sources")

        def fake_fetch(source, force, now):
            if source["url"].startswith("https://a."):
                raise RuntimeError("boom")
            return FetchResult.skipped(source["url"], source)

        mocker.patch.object(ext, "_fetch_source", side_effect=fake_fetch)
        mocker.patch("doc_ingest.core.qdrant.upsert")
        ext.sync_external(force=True)
        assert ext._save_sources.called  # 失敗しても最後まで進む


class TestOversizedPage:
    def test_a_page_over_the_limit_is_reported_failed_and_nothing_is_stored(self, mocker, caplog):
        """#224: 巨大な応答を全量メモリに読まない。上限超過は取得失敗として扱う。"""
        import logging

        import doc_ingest.ingest.external as ext
        from doc_ingest.core.url_guard import UnsafeURLError

        mocker.patch("time.sleep")
        mocker.patch.object(ext, "assert_safe_url")
        mocker.patch.object(
            ext,
            "safe_get",
            side_effect=UnsafeURLError(
                "response exceeds 52428800 bytes: 'https://docs.example.com/x'"
            ),
        )
        up = mocker.patch("doc_ingest.core.qdrant.upsert")
        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            result = ext._fetch_source({"url": "https://docs.example.com/x"}, force=True, now="n")
        assert result.status == "failed" and result.points == []
        up.assert_not_called()
        assert "blocked" in caplog.text and "exceeds" in caplog.text


ARTICLE_HTML = (
    "<html><head><title>Guide</title><script>var tracker = 1;</script></head><body>"
    "<nav><a href='/'>home</a></nav><article><h1>Install Guide</h1>"
    + "".join(
        f"<p>Paragraph {i}: this sentence explains how the installation works in detail, "
        "covering prerequisites, configuration and verification steps for operators.</p>"
        for i in range(8)
    )
    + "</article><script>alert('x')</script></body></html>"
)


class TestExternalHtml:
    """#399: HTML 応答は markdown 抽出してから chunk する。生 HTML は格納しない (#40)。"""

    URL = "https://example.com/api"

    def _mock(self, mocker, headers, text, etag='"new"'):
        respx.get(self.URL).mock(
            return_value=httpx.Response(200, text=text, headers={**headers, "etag": etag})
        )
        return mocker.patch("doc_ingest.ingest.external.extract_markdown", wraps=_real_extract())

    @respx.mock
    def test_html_response_is_extracted_into_chunks(self, mock_sources, mocker):
        extract = self._mock(mocker, {"content-type": "text/html; charset=utf-8"}, ARTICLE_HTML)
        from doc_ingest.ingest.external import sync_external

        sync_external(force=True)

        extract.assert_called_once()
        qdrant.upsert.assert_called_once()
        points = qdrant.upsert.call_args[0][1]
        assert points
        for p in points:
            for raw in ("<html", "<script", "<nav", "</p>"):
                assert raw not in p["text"]
        assert "Install Guide" in "".join(p["text"] for p in points)

    @respx.mock
    def test_empty_extraction_skips_and_keeps_etag(self, mock_sources, mocker):
        respx.get(self.URL).mock(
            return_value=httpx.Response(
                200, text=ARTICLE_HTML, headers={"content-type": "text/html", "etag": '"new"'}
            )
        )
        mocker.patch("doc_ingest.ingest.external.extract_markdown", return_value=None)
        source = {**SOURCES[0], "last_etag": '"old"'}
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=[source])
        replace = mocker.patch("doc_ingest.ingest.external.replace_points")
        from doc_ingest.ingest.external import _fetch_source, sync_external

        result = _fetch_source(dict(source), force=True, now="n")
        assert result.status == "skipped"
        assert result.points == []

        sync_external(force=True)

        qdrant.upsert.assert_not_called()
        qdrant.delete_by_ids.assert_not_called()
        replace.assert_not_called()
        assert source["last_etag"] == '"old"'
        assert "failed_at" not in source

    @respx.mock
    def test_doctype_body_without_content_type_is_treated_as_html(self, mock_sources, mocker):
        html = "<!DOCTYPE html>\n" + ARTICLE_HTML
        extract = self._mock(mocker, {}, html)
        from doc_ingest.ingest.external import sync_external

        sync_external(force=True)

        extract.assert_called_once_with(html)
        qdrant.upsert.assert_called_once()
        assert "<script" not in "".join(p["text"] for p in qdrant.upsert.call_args[0][1])


def _real_extract():
    from doc_ingest.core.html import extract_markdown

    return extract_markdown


class TestExternalTrust:
    @respx.mock
    def test_points_are_marked_external(self, mocker):
        """取り込んだ外部文書は trust=external で保存する (#225)。"""
        sources = [
            {
                "url": "https://example.com/doc",
                "type": "external-api",
                "check_interval": "weekly",
                "tags": [],
                "last_etag": "",
                "last_synced": "",
            }
        ]
        respx.get("https://example.com/doc").mock(
            return_value=httpx.Response(
                200,
                text="## S\n" + "word " * 30,
                headers={"content-type": "text/markdown"},
            )
        )
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=sources)
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.delete_by_ids")
        up = mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.external import sync_external

        sync_external(force=True)

        points = up.call_args[0][1]
        assert points and {p["trust"] for p in points} == {"external"}


class TestApplyResult:
    """Phase 2 の「ソース1件の反映」。status ごとの source 更新と集計を固定する。"""

    def test_failed_records_failed_at_and_counts(self):
        s = {"url": "u"}
        sm = _Summary()
        _apply_result(FetchResult.failed("u", s), "T", False, sm)
        assert s["failed_at"] == "T" and sm.failed == ["u"] and sm.changed and sm.synced == 0

    def test_skipped_touches_nothing(self):
        s = {"url": "u"}
        sm = _Summary()
        _apply_result(FetchResult.skipped("u", s), "T", False, sm)
        assert s == {"url": "u"} and sm.skipped == ["u"] and not sm.changed
        assert sm.failed == [] and sm.synced == 0

    def test_304_clears_a_stale_failed_at_and_marks_changed(self):
        """#493: 304 = 保存済みが最新。一時失敗の記録を残さず、保存対象にする。"""
        s = {"url": "u", "failed_at": "old"}
        sm = _Summary()
        _apply_result(FetchResult.skipped("u", s, not_modified=True), "T", False, sm)
        assert "failed_at" not in s and sm.changed and sm.skipped == ["u"] and sm.failed == []

    def test_other_skips_keep_failed_at(self):
        """304 以外の skip (空本文など) は成功を意味しないので failed_at を残す。"""
        s = {"url": "u", "failed_at": "old"}
        sm = _Summary()
        _apply_result(FetchResult.skipped("u", s), "T", False, sm)
        assert s["failed_at"] == "old" and not sm.changed

    def test_304_dry_run_does_not_touch_failed_at(self):
        s = {"url": "u", "failed_at": "old"}
        sm = _Summary()
        _apply_result(FetchResult.skipped("u", s, not_modified=True), "T", True, sm)
        assert s["failed_at"] == "old" and not sm.changed

    def test_ready_writes_and_updates_metadata(self, mocker):
        rp = mocker.patch("doc_ingest.ingest.external.replace_points")
        s = {"url": "u", "failed_at": "old"}
        sm = _Summary()
        _apply_result(FetchResult.ready("u", s, "e1", [{"id": "a"}, {"id": "b"}]), "T", False, sm)
        rp.assert_called_once()
        assert s == {"url": "u", "last_etag": "e1", "last_synced": "T"}
        assert (sm.synced, sm.total_chunks, sm.changed) == (1, 2, True)

    def test_ready_without_etag_keeps_the_stored_one(self, mocker):
        mocker.patch("doc_ingest.ingest.external.replace_points")
        s = {"url": "u", "last_etag": "old"}
        _apply_result(FetchResult.ready("u", s, "", [{"id": "a"}]), "T", False, _Summary())
        assert s["last_etag"] == "old"

    def test_write_error_marks_failed_without_syncing(self, mocker):
        mocker.patch("doc_ingest.ingest.external.replace_points", side_effect=RuntimeError("x"))
        s = {"url": "u"}
        sm = _Summary()
        _apply_result(FetchResult.ready("u", s, "e", [{"id": "a"}]), "T", False, sm)
        assert s["failed_at"] == "T" and "last_synced" not in s
        assert sm.failed == ["u"] and sm.synced == 0 and sm.total_chunks == 0

    def test_dry_run_writes_nothing(self, mocker):
        rp = mocker.patch("doc_ingest.ingest.external.replace_points")
        s = {"url": "u"}
        sm = _Summary()
        _apply_result(FetchResult.ready("u", s, "e", [{"id": "a"}]), "T", True, sm)
        rp.assert_not_called()
        assert s == {"url": "u"} and not sm.changed and sm.synced == 0


class TestExternalState:
    """実行状態の分離 (#291) の境界ケース。"""

    @staticmethod
    def _paths(tmp_path, monkeypatch, cfg_text):
        import doc_ingest.ingest.external as ext

        cfg = tmp_path / "external.yaml"
        cfg.write_text(cfg_text)
        monkeypatch.setattr(ext, "SOURCES_FILE", cfg)
        monkeypatch.setattr(ext, "STATE_FILE", tmp_path / "external.state.yaml")
        return ext, cfg

    @pytest.mark.parametrize("bad", ["- a\n- b\n", "https://a.example: oops\n", "{unclosed: [\n"])
    def test_corrupt_state_is_ignored(self, tmp_path, monkeypatch, bad):
        ext, _ = self._paths(
            tmp_path, monkeypatch, "- url: https://a.example\n  last_synced: seed\n"
        )
        ext.STATE_FILE.write_text(bad)
        assert ext._load_sources()[0]["last_synced"] == "seed"

    def test_duplicate_url_raises(self, tmp_path, monkeypatch):
        ext, _ = self._paths(
            tmp_path, monkeypatch, "- url: https://a.example\n- url: https://a.example\n"
        )
        with pytest.raises(ValueError, match="duplicate url"):
            ext._load_sources()

    def test_exact_duplicate_url_error_does_not_show_the_query(self, tmp_path, monkeypatch):
        """#359: 完全に同じ URL の重複エラーにも、query のトークンを出さない。"""
        ext, _ = self._paths(
            tmp_path,
            monkeypatch,
            "- url: https://a.example/api?token=SECRET\n- url: https://a.example/api?token=SECRET\n",
        )
        with pytest.raises(ValueError, match="duplicate url") as ei:
            ext._load_sources()
        assert "SECRET" not in str(ei.value) and "https://a.example/api" in str(ei.value)

    def test_urls_differing_only_in_query_raise(self, tmp_path, monkeypatch):
        """#359: query を伏せた source_url が衝突すると、一方の sync が他方の point を消す。設定で弾く。"""
        ext, _ = self._paths(
            tmp_path,
            monkeypatch,
            "- url: https://a.example/api?id=1&token=SECRET\n- url: https://a.example/api?id=2\n",
        )
        with pytest.raises(ValueError, match="duplicate url") as ei:
            ext._load_sources()
        assert "SECRET" not in str(ei.value) and "https://a.example/api" in str(ei.value)

    def test_url_differing_only_in_fragment_raises(self, tmp_path, monkeypatch):
        ext, _ = self._paths(
            tmp_path, monkeypatch, "- url: https://a.example/p#a\n- url: https://a.example/p\n"
        )
        with pytest.raises(ValueError, match="duplicate url"):
            ext._load_sources()

    def test_distinct_paths_with_queries_are_accepted(self, tmp_path, monkeypatch):
        ext, _ = self._paths(
            tmp_path,
            monkeypatch,
            "- url: https://a.example/x?t=1\n- url: https://a.example/y?t=1\n",
        )
        assert len(ext._load_sources()) == 2

    def test_shipped_sources_have_no_stripped_duplicates(self):
        import doc_ingest.ingest.external as ext

        assert ext._load_sources()  # sources/external.yaml の現行設定が検証を通る

    def test_save_failure_leaves_no_tmp(self, tmp_path, monkeypatch):
        ext, _ = self._paths(tmp_path, monkeypatch, "- url: https://a.example\n")

        def boom(*a, **k):
            raise RuntimeError("dump failed")

        monkeypatch.setattr(ext._yaml, "dump", boom)
        with pytest.raises(RuntimeError):
            ext._save_sources([{"url": "https://a.example", "last_synced": "t"}])
        assert list(tmp_path.glob("*.tmp")) == []
        assert not ext.STATE_FILE.exists()

    def test_sync_leaves_config_untouched_and_writes_state(self, tmp_path, monkeypatch, mocker):
        cfg_text = "# keep me\n- url: https://a.example\n  type: external-api\n"
        ext, cfg = self._paths(tmp_path, monkeypatch, cfg_text)

        def fake_fetch(source, force, now):
            return FetchResult.ready(source["url"], source, "etag-1", [{"id": 1}])

        mocker.patch("doc_ingest.ingest.external._fetch_source", side_effect=fake_fetch)
        mocker.patch("doc_ingest.ingest.external.replace_points")
        mocker.patch("doc_ingest.ingest.external._notify_discord")
        ext.sync_external()

        assert cfg.read_text() == cfg_text
        from ruamel.yaml import YAML

        st = YAML().load(ext.STATE_FILE.read_text())["https://a.example"]
        assert st["last_etag"] == "etag-1" and st["last_synced"]


class TestSyncUrlQueryIsRedacted:
    """#359: 同期元 URL の query/fragment (署名・トークン) をログ・Discord 通知・payload に出さない。"""

    WEBHOOK = "https://discord.example.invalid/api/webhooks/0000/dummy-token"
    BARE = "https://example.com/api"
    RAW = "https://example.com/api?token=SECRET#frag-SECRET"

    @pytest.fixture
    def run(self, mocker):
        """RAW を 1 件だけ持つ sync を回し (Qdrant・状態ファイルは差し替え)、観測点を返す。"""
        import doc_ingest.ingest.external as ext

        override_settings(discord_webhook_url=self.WEBHOOK)
        source = {"url": self.RAW, "type": "external-api"}
        mocker.patch.object(ext, "_load_sources", return_value=[source])
        mocker.patch.object(ext, "_save_sources")
        mocker.patch("time.sleep")
        rp = mocker.patch.object(ext, "replace_points")
        hook = respx.post(self.WEBHOOK).mock(return_value=httpx.Response(204))
        return ext, rp, hook

    @staticmethod
    def _log(caplog) -> str:
        """doc_ingest.ingest.external のログだけ。httpx 自身のリクエストログは cli.py が WARNING に抑える。"""
        return "\n".join(
            r.getMessage() for r in caplog.records if r.name == "doc_ingest.ingest.external"
        )

    @staticmethod
    def _discord(hook) -> str:
        return json.loads(hook.calls.last.request.content)["content"]

    @respx.mock
    def test_success_log_payload_and_replace_key_have_no_query(self, run, caplog):
        ext, rp, hook = run
        respx.get(host="example.com").mock(
            return_value=httpx.Response(200, text="## S\n" + "x" * 200, headers={"etag": '"e"'})
        )
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "SECRET" not in self._log(caplog) and "synced " + self.BARE in self._log(caplog)
        _, key, value, points = rp.call_args[0]
        assert (key, value) == ("source_url", self.BARE)
        assert points and all(p["source_url"] == self.BARE for p in points)
        assert "SECRET" not in self._discord(hook)

    @respx.mock
    def test_dry_run_log_has_no_query(self, run, caplog):
        ext, _, _ = run
        respx.get(host="example.com").mock(
            return_value=httpx.Response(200, text="## S\n" + "x" * 200)
        )
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True, dry_run=True)
        assert "SECRET" not in self._log(caplog) and "dry-run " + self.BARE in self._log(caplog)

    @respx.mock
    def test_gave_up_shows_bare_url_in_log_and_discord(self, run, caplog):
        ext, _, hook = run
        respx.get(host="example.com").mock(return_value=httpx.Response(503))
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "SECRET" not in self._log(caplog) and "failed " + self.BARE in self._log(caplog)
        content = self._discord(hook)
        assert "SECRET" not in content and self.BARE in content

    @respx.mock
    def test_http_error_log_has_no_query(self, run, caplog):
        ext, _, hook = run
        respx.get(host="example.com").mock(return_value=httpx.Response(404))
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "SECRET" not in self._log(caplog) and "SECRET" not in self._discord(hook)

    @respx.mock
    def test_skipped_log_and_discord_list_have_no_query(self, run, caplog):
        ext, _, hook = run
        respx.get(host="example.com").mock(return_value=httpx.Response(200, text="tiny"))
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "no chunks extracted" in self._log(caplog) and "SECRET" not in self._log(caplog)
        content = self._discord(hook)
        assert "SECRET" not in content and f"skipped: 1 ({self.BARE})" in content

    @respx.mock
    def test_blocked_unsafe_url_log_has_no_query(self, run, caplog):
        ext, _, _ = run
        ext._load_sources.return_value[0]["url"] = "http://127.0.0.1/api?token=SECRET"
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "blocked" in self._log(caplog) and "SECRET" not in self._log(caplog)

    def test_retry_and_blocked_logs_from_fetch_with_retry_have_no_query(self, mocker, caplog):
        import doc_ingest.ingest.external as ext

        mocker.patch("time.sleep")
        mocker.patch.object(ext, "safe_get", side_effect=httpx.ConnectError("refused"))
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            assert ext._fetch_with_retry(self.RAW, {}) is None
        assert "retry" in self._log(caplog) and "SECRET" not in self._log(caplog)
        caplog.clear()
        mocker.patch.object(ext, "safe_get", side_effect=ext.UnsafeURLError(f"bad {self.RAW!r}"))
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            assert ext._fetch_with_retry(self.RAW, {}) is None
        assert "blocked" in self._log(caplog) and "SECRET" not in self._log(caplog)

    @respx.mock
    def test_write_failure_log_and_failed_list_have_no_query(self, run, caplog, mocker):
        ext, rp, hook = run
        rp.side_effect = RuntimeError("down")
        ready = FetchResult.ready(self.RAW, ext._load_sources()[0], "e", [{"id": "p"}])
        mocker.patch.object(ext, "_fetch_source", return_value=ready)
        with caplog.at_level(logging.DEBUG, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        assert "SECRET" not in self._log(caplog) and "SECRET" not in self._discord(hook)


class TestWorkerExceptionFallbackIsRedacted:
    """#359: _fetch_source が例外を投げたときの Phase 1 フォールバックログにも query を出さない。"""

    def test_unexpected_exception_log_has_no_query_but_failure_is_recorded(self, mocker, caplog):
        import doc_ingest.ingest.external as ext

        raw = "https://docs.example.com/x?token=SECRET#frag-SECRET"
        source = {"url": raw}
        mocker.patch.object(ext, "_load_sources", return_value=[source])
        mocker.patch.object(ext, "_save_sources")
        mocker.patch.object(ext, "_fetch_source", side_effect=RuntimeError("boom"))
        with caplog.at_level(logging.WARNING, logger="doc_ingest.ingest.external"):
            ext.sync_external(force=True)
        text = "\n".join(
            r.getMessage() for r in caplog.records if r.name == "doc_ingest.ingest.external"
        )
        assert "SECRET" not in text and "failed https://docs.example.com/x → RuntimeError" in text
        assert "failed_at" in source


class TestShortSectionsAreMergedNotSkipped:
    """#452: 本文全体が短いときだけ skip。短い節が複数あり合計 10 token 以上なら 1 チャンクで取り込む。"""

    @respx.mock
    def test_several_short_sections_totalling_10_tokens_are_ingested(self, mock_sources, mocker):
        body = "## Status\nAccepted\n\n## 結論\n以上で決定とする\n\n## Date\n2026-12-01\n"
        respx.get("https://example.com/api").mock(return_value=httpx.Response(200, text=body))
        replace = mocker.patch("doc_ingest.ingest.external.replace_points")
        from doc_ingest.ingest.external import sync_external

        sync_external()

        replace.assert_called_once()
        points = replace.call_args.args[-1]
        assert len(points) == 1
        assert "Accepted" in points[0]["text"] and "以上" in points[0]["text"]

    @respx.mock
    def test_short_error_page_is_still_skipped(self, mock_sources, mocker):
        respx.get("https://example.com/api").mock(
            return_value=httpx.Response(200, text="## Error\nnot found")
        )
        replace = mocker.patch("doc_ingest.ingest.external.replace_points")
        from doc_ingest.ingest.external import sync_external

        sync_external()

        replace.assert_not_called()


class TestSyncPrune:
    """#492: external.yaml から外した URL の point は --prune のときだけ消す。"""

    @pytest.fixture
    def env(self, tmp_path, monkeypatch, mocker):
        import doc_ingest.ingest.external as ext

        cfg = tmp_path / "external.yaml"
        cfg.write_text("- url: https://keep.example/a?t=1\n")
        monkeypatch.setattr(ext, "SOURCES_FILE", cfg)
        monkeypatch.setattr(ext, "STATE_FILE", tmp_path / "external.state.yaml")
        mocker.patch("doc_ingest.ingest.external._notify_discord")
        mocker.patch(
            "doc_ingest.ingest.external._fetch_source",
            side_effect=lambda s, f, n: FetchResult.skipped(s["url"], s),
        )
        mocker.patch(
            "doc_ingest.ingest.external.payload_values",
            return_value={"https://keep.example/a", "https://gone.example/b"},
        )
        rp = mocker.patch("doc_ingest.ingest.external.replace_points")
        return ext, rp

    def test_default_keeps_points_of_removed_urls(self, env):
        ext, rp = env
        ext.sync_external()
        rp.assert_not_called()

    def test_prune_deletes_only_urls_not_in_config(self, env):
        ext, rp = env
        assert ext.sync_external(prune=True) == 0
        rp.assert_called_once_with(ext.COLLECTION, "source_url", "https://gone.example/b", [])

    def test_prune_dry_run_deletes_nothing(self, env):
        ext, rp = env
        ext.sync_external(prune=True, dry_run=True)
        rp.assert_not_called()

    def test_prune_failure_is_counted_and_does_not_stop_the_rest(self, env):
        ext, rp = env
        rp.side_effect = RuntimeError("boom")
        assert ext.sync_external(prune=True) == 1

    def test_prune_scroll_failure_still_finishes_sync_and_counts_failure(self, env, mocker):
        """#508: 一覧取得の失敗でも _finish_sync (保存・通知) まで進み、失敗数 1 を返す。"""
        ext, rp = env
        mocker.patch(
            "doc_ingest.ingest.external.payload_values", side_effect=RuntimeError("scroll boom")
        )
        finish = mocker.spy(ext, "_finish_sync")

        assert ext.sync_external(prune=True) == 1

        finish.assert_called_once()
        rp.assert_not_called()

    def test_prune_lists_only_external_api_points(self, env, mocker):
        """#508: 他ツールが同じ collection に書いた point は対象にしない。"""
        ext, _ = env
        pv = mocker.patch("doc_ingest.ingest.external.payload_values", return_value=set())
        ext.sync_external(prune=True)
        assert pv.call_args.kwargs["must"] == {"source": "external-api"}

    def test_prune_logs_and_fails_with_stripped_url(self, env, mocker):
        """#508: 古い point に query 付きの値が残っていても、ログ・failed に query を出さない。"""
        ext, rp = env
        mocker.patch(
            "doc_ingest.ingest.external.payload_values",
            return_value={"https://gone.example/b?token=SECRET"},
        )
        rp.side_effect = RuntimeError("boom")
        log = mocker.patch.object(ext, "_log")
        notify = mocker.patch("doc_ingest.ingest.external._notify_discord")

        assert ext.sync_external(prune=True) == 1

        # 削除は保存値で一致させる
        assert rp.call_args.args[2] == "https://gone.example/b?token=SECRET"
        assert "SECRET" not in str(log.mock_calls)
        assert "SECRET" not in str(notify.call_args)

    def test_state_of_a_removed_url_is_dropped_so_re_adding_refetches(self, env):
        ext, _ = env
        from ruamel.yaml import YAML

        ext.STATE_FILE.write_text(
            "https://gone.example/b:\n  last_etag: old\nhttps://keep.example/a?t=1:\n  last_etag: k\n"
        )
        ext.sync_external(prune=True)
        state = YAML().load(ext.STATE_FILE.read_text())
        assert "https://gone.example/b" not in state
        assert state["https://keep.example/a?t=1"]["last_etag"] == "k"
