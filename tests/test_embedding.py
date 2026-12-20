"""Tests for doc_ingest/core/embedding.py: batching, retry, auth, primary→fallback routing (#155)."""

from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import doc_ingest.core.embedding as emb
from doc_ingest.core.config import get_settings
from tests.conftest import override_settings


@respx.mock
def test_embed_subbatches(monkeypatch):
    override_settings(embed_batch=4)
    seen = []

    def responder(request):
        import json

        n = len(json.loads(request.content)["texts"])
        seen.append(n)
        return httpx.Response(200, json={"vectors": [[0.0] * 768] * n})

    respx.post(get_settings().embed_url).mock(side_effect=responder)
    vectors = emb.embed(["t"] * 10)
    assert len(vectors) == 10
    assert seen == [4, 4, 2]  # 10 texts → 4+4+2 across three POSTs


def test_embed_api_key_none_when_unset(monkeypatch):
    """EMBED_API_KEY resolves to None when env var is absent or empty."""
    override_settings(embed_api_key=None)
    assert get_settings().embed_api_key is None


@respx.mock
def test_embed_omits_auth_header_when_key_unset(monkeypatch):
    """No X-API-Key header is sent when EMBED_API_KEY is None."""
    override_settings(embed_api_key=None)
    override_settings(embed_batch=16)
    received_headers = {}

    def responder(request):
        received_headers.update(dict(request.headers))
        return httpx.Response(200, json={"vectors": [[0.0] * 768]})

    respx.post(get_settings().embed_url).mock(side_effect=responder)
    emb.embed(["t"])
    assert "x-api-key" not in received_headers


@respx.mock
def test_embed_sends_auth_header_when_key_set(monkeypatch):
    """X-API-Key header is sent when EMBED_API_KEY is set."""
    override_settings(embed_api_key="secret-key")
    override_settings(embed_batch=16)
    received_headers = {}

    def responder(request):
        received_headers.update(dict(request.headers))
        return httpx.Response(200, json={"vectors": [[0.0] * 768]})

    respx.post(get_settings().embed_url).mock(side_effect=responder)
    emb.embed(["t"])
    assert received_headers.get("x-api-key") == "secret-key"


@respx.mock
def test_embed_retries_on_timeout(monkeypatch):
    override_settings(embed_batch=16)
    calls = {"n": 0}

    def responder(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json={"vectors": [[0.0] * 768]})

    respx.post(get_settings().embed_url).mock(side_effect=responder)
    mock_sleep = MagicMock()
    with patch("time.sleep", mock_sleep):
        vectors = emb.embed(["t"])
    assert len(vectors) == 1
    assert calls["n"] == 2  # first attempt timed out, second succeeded
    mock_sleep.assert_called_once_with(1)  # 2**0 = 1s after first failure


PRIMARY_URL = "http://primary:9093/embed/batch"


FALLBACK_URL = "http://fallback:9092/embed/batch"


@respx.mock
def test_fallback_on_connect_error(monkeypatch):
    """When primary is unreachable, fallback URL is used."""
    override_settings(embed_batch=16)
    override_settings(embed_url=PRIMARY_URL)
    override_settings(embed_fallback_url=FALLBACK_URL)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 1)

    respx.post(PRIMARY_URL).mock(side_effect=httpx.ConnectError("refused"))
    respx.post(FALLBACK_URL).mock(return_value=httpx.Response(200, json={"vectors": [[0.1] * 768]}))

    with patch("time.sleep"):
        vecs = emb.embed(["test"])
    assert len(vecs) == 1


@respx.mock
def test_fallback_on_501(monkeypatch):
    """When primary returns 501 (collection not served), fallback is tried immediately."""
    override_settings(embed_batch=16)
    override_settings(embed_url=PRIMARY_URL)
    override_settings(embed_fallback_url=FALLBACK_URL)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)

    primary_calls = {"n": 0}

    def primary_responder(request):
        primary_calls["n"] += 1
        return httpx.Response(501, json={"detail": "not served"})

    respx.post(PRIMARY_URL).mock(side_effect=primary_responder)
    respx.post(FALLBACK_URL).mock(return_value=httpx.Response(200, json={"vectors": [[0.2] * 768]}))

    with patch("time.sleep"):
        vecs = emb.embed(["snippet code"])
    assert len(vecs) == 1
    assert primary_calls["n"] == 1  # no retry on 501


def test_no_url_configured_raises_embedding_error():
    """#493: 素の RuntimeError だと CLI の _runtime_failures が捕まえずトレースバックになる。"""
    override_settings(embed_url="", embed_fallback_url="")

    with pytest.raises(emb.EmbeddingError, match="EMBED_URL"):
        emb.embed(["test"])


@respx.mock
def test_no_fallback_when_unset(monkeypatch):
    """When EMBED_FALLBACK_URL is empty, error propagates as before."""
    override_settings(embed_batch=16)
    override_settings(embed_url=PRIMARY_URL)
    override_settings(embed_fallback_url="")
    monkeypatch.setattr(emb, "EMBED_RETRIES", 1)

    respx.post(PRIMARY_URL).mock(side_effect=httpx.ConnectError("refused"))

    import pytest

    with patch("time.sleep"), pytest.raises(httpx.ConnectError):
        emb.embed(["test"])


@respx.mock
def test_primary_used_when_available(monkeypatch):
    """When primary is healthy, fallback URL is never called."""
    override_settings(embed_batch=16)
    override_settings(embed_url=PRIMARY_URL)
    override_settings(embed_fallback_url=FALLBACK_URL)

    fallback_calls = {"n": 0}

    def fallback_responder(request):
        fallback_calls["n"] += 1
        return httpx.Response(200, json={"vectors": [[0.3] * 768]})

    respx.post(PRIMARY_URL).mock(return_value=httpx.Response(200, json={"vectors": [[0.4] * 768]}))
    respx.post(FALLBACK_URL).mock(side_effect=fallback_responder)

    vecs = emb.embed(["test"])
    assert len(vecs) == 1
    assert fallback_calls["n"] == 0


@respx.mock
def test_embed_retries_on_http_500_then_succeeds(monkeypatch):
    """5xx (501 を除く) はリトライ対象。501 と 408/429 以外の 4xx は即フォールバック (#454)。"""
    override_settings(embed_batch=16)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    calls = {"n": 0}

    def responder(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500)
        return httpx.Response(200, json={"vectors": [[0.0] * 768]})

    respx.post(get_settings().embed_url).mock(side_effect=responder)
    with patch("time.sleep") as sleep:
        assert len(emb.embed(["t"])) == 1
    assert calls["n"] == 2
    sleep.assert_called_once_with(1)


@respx.mock
def test_embed_http_500_exhausted_raises_embedding_error(monkeypatch):
    override_settings(embed_batch=16)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    override_settings(embed_fallback_url="")
    route = respx.post(get_settings().embed_url).mock(return_value=httpx.Response(500))
    with patch("time.sleep"), pytest.raises(emb.EmbeddingError, match="HTTP 500"):
        emb.embed(["t"])
    assert route.call_count == 3


@respx.mock
def test_embed_http_401_is_not_retried_and_goes_to_fallback(monkeypatch):
    """#454: 恒久的な 4xx はリトライ (sleep) せず、すぐ fallback URL へ進む。"""
    override_settings(embed_batch=16)
    override_settings(embed_url=PRIMARY_URL)
    override_settings(embed_fallback_url=FALLBACK_URL)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    primary = respx.post(PRIMARY_URL).mock(return_value=httpx.Response(401))
    respx.post(FALLBACK_URL).mock(return_value=httpx.Response(200, json={"vectors": [[0.1] * 768]}))
    with patch("time.sleep") as sleep:
        assert len(emb.embed(["t"])) == 1
    assert primary.call_count == 1
    sleep.assert_not_called()


@respx.mock
def test_embed_http_500_is_retried_before_fallback(monkeypatch):
    override_settings(embed_batch=16)
    override_settings(embed_url=PRIMARY_URL)
    override_settings(embed_fallback_url=FALLBACK_URL)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    primary = respx.post(PRIMARY_URL).mock(return_value=httpx.Response(500))
    respx.post(FALLBACK_URL).mock(return_value=httpx.Response(200, json={"vectors": [[0.1] * 768]}))
    with patch("time.sleep") as sleep:
        assert len(emb.embed(["t"])) == 1
    assert primary.call_count == 3
    assert sleep.call_count == 2


@respx.mock
@pytest.mark.parametrize("status", [408, 429])
def test_embed_http_408_429_are_retried(monkeypatch, status):
    override_settings(embed_batch=16)
    override_settings(embed_fallback_url="")
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    route = respx.post(get_settings().embed_url).mock(return_value=httpx.Response(status))
    with patch("time.sleep"), pytest.raises(emb.EmbeddingError):
        emb.embed(["t"])
    assert route.call_count == 3


@respx.mock
def test_embed_http_501_is_not_retried(monkeypatch):
    override_settings(embed_batch=16)
    override_settings(embed_fallback_url="")
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    route = respx.post(get_settings().embed_url).mock(return_value=httpx.Response(501))
    with patch("time.sleep") as sleep, pytest.raises(emb.EmbeddingError):
        emb.embed(["t"])
    assert route.call_count == 1
    sleep.assert_not_called()


@respx.mock
def test_embed_fallback_use_is_logged(monkeypatch, caplog):
    import logging

    override_settings(embed_batch=16)
    override_settings(embed_url=PRIMARY_URL)
    override_settings(embed_fallback_url=FALLBACK_URL)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 1)
    respx.post(PRIMARY_URL).mock(side_effect=httpx.ConnectError("refused"))
    respx.post(FALLBACK_URL).mock(return_value=httpx.Response(200, json={"vectors": [[0.1] * 768]}))
    with patch("time.sleep"), caplog.at_level(logging.WARNING, logger="doc_ingest.core.embedding"):
        emb.embed(["t"])
    assert "using fallback" in caplog.text
    assert "unreachable" in caplog.text


@respx.mock
def test_embed_logs_do_not_leak_url_query_or_userinfo(monkeypatch, caplog):
    import logging

    primary = "http://user:PASSWD@embed.test/embed?token=SECRET"
    fallback = "http://embed-fb.test/embed?token=FBSECRET"
    override_settings(embed_batch=16)
    override_settings(embed_url=primary)
    override_settings(embed_fallback_url=fallback)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 2)
    respx.post(primary).mock(side_effect=httpx.ReadTimeout("slow"))
    respx.post(fallback).mock(return_value=httpx.Response(200, json={"vectors": [[0.1] * 768]}))
    with patch("time.sleep"), caplog.at_level(logging.DEBUG, logger="doc_ingest.core.embedding"):
        emb.embed(["t"])
    assert "retry" in caplog.text and "using fallback" in caplog.text
    for secret in ("SECRET", "PASSWD", "FBSECRET"):
        assert secret not in caplog.text


@respx.mock
def test_embed_non_http_error_is_not_retried(monkeypatch):
    """壊れたレスポンスはリトライせず、EmbeddingError として伝播する (#398: 旧 KeyError)。"""
    override_settings(embed_batch=16)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    route = respx.post(get_settings().embed_url).mock(
        return_value=httpx.Response(200, json={"nope": 1})
    )
    with patch("time.sleep") as sleep, pytest.raises(emb.EmbeddingError):
        emb.embed(["t"])
    assert route.call_count == 1
    sleep.assert_not_called()


@respx.mock
def test_http_mode_is_sent_as_given_and_defaults_to_index(monkeypatch):
    """#222: 検索クエリは mode="search" で送る (サービスが query: を付ける)。既定は "index"。"""
    import json

    override_settings(embed_batch=16)
    modes = []

    def responder(request):
        modes.append(json.loads(request.content)["mode"])
        return httpx.Response(200, json={"vectors": [[0.0] * 768]})

    respx.post(get_settings().embed_url).mock(side_effect=responder)
    emb.embed(["doc"])
    emb.embed(["doc"], mode="index")
    emb.embed(["a query"], mode="search")
    assert modes == ["index", "index", "search"]


@respx.mock
def test_search_mode_survives_the_fallback_url(monkeypatch):
    import json

    primary, fallback = "http://primary:9093/embed/batch", "http://fallback:9092/embed/batch"
    override_settings(embed_batch=16)
    override_settings(embed_url=primary)
    override_settings(embed_fallback_url=fallback)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 1)
    respx.post(primary).mock(side_effect=httpx.ConnectError("refused"))
    seen = []

    def fb(request):
        seen.append(json.loads(request.content)["mode"])
        return httpx.Response(200, json={"vectors": [[0.1] * 768]})

    respx.post(fallback).mock(side_effect=fb)
    with patch("time.sleep"):
        emb.embed(["q"], mode="search")
    assert seen == ["search"]


def test_an_unknown_mode_is_rejected_before_any_request(monkeypatch):
    monkeypatch.setattr(emb, "_embed_batch", lambda b, m: pytest.fail("must not be called"))
    with pytest.raises(ValueError, match="mode"):
        emb.embed(["x"], mode="query")  # type: ignore[arg-type]  # "search" が正しい綴り


def test_embed_passes_the_mode_to_every_sub_batch(monkeypatch):
    seen = []
    override_settings(embed_batch=2)
    monkeypatch.setattr(emb, "_embed_batch", lambda b, m: seen.append(m) or [[0.0]] * len(b))
    emb.embed(["a", "b", "c", "d", "e"], mode="search")
    assert seen == ["search", "search", "search"]


class TestTransportErrorsAreRetriedAndFallBack:
    """#229: ReadError / RemoteProtocolError などはリトライもフォールバックも対象外だった。"""

    PRIMARY, FALLBACK = "http://primary:9093/embed/batch", "http://fallback:9092/embed/batch"

    @pytest.fixture(autouse=True)
    def _setup(self, monkeypatch):
        override_settings(embed_batch=16)
        override_settings(embed_url=self.PRIMARY)
        override_settings(embed_fallback_url=self.FALLBACK)
        monkeypatch.setattr(emb, "EMBED_RETRIES", 2)

    @respx.mock
    @pytest.mark.parametrize(
        "exc",
        [
            httpx.ReadError("connection reset"),
            httpx.RemoteProtocolError("server disconnected"),
            httpx.WriteError("broken pipe"),
            httpx.ProxyError("proxy"),
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_falls_back_after_retrying_the_primary(self, exc):
        primary = respx.post(self.PRIMARY).mock(side_effect=exc)
        respx.post(self.FALLBACK).mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1] * 768]})
        )
        with patch("time.sleep"):
            assert emb.embed(["t"]) == [[0.1] * 768]
        assert primary.call_count == 2  # EMBED_RETRIES 回リトライしてから

    @respx.mock
    def test_without_a_fallback_the_original_error_is_raised(self, monkeypatch):
        override_settings(embed_fallback_url="")
        respx.post(self.PRIMARY).mock(side_effect=httpx.ReadError("reset"))
        with patch("time.sleep"), pytest.raises(httpx.ReadError):
            emb.embed(["t"])

    @respx.mock
    def test_a_decoding_error_is_not_retried(self):
        """通信系ではない (壊れた応答) ので、リトライしても同じ。即座に伝播する。"""
        route = respx.post(self.PRIMARY).mock(side_effect=httpx.DecodingError("bad gzip"))
        with patch("time.sleep") as sleep, pytest.raises(httpx.DecodingError):
            emb.embed(["t"])
        assert route.call_count == 1
        sleep.assert_not_called()


class TestVectorCountIsChecked:
    """#229: サーバーが入力より少ないベクトルを返すと、呼び出し側の zip が後ろを黙って落とした。"""

    @respx.mock
    def test_http_short_response_raises(self, monkeypatch):
        override_settings(embed_batch=16)
        respx.post(get_settings().embed_url).mock(
            return_value=httpx.Response(200, json={"vectors": [[0.0]]})
        )
        with pytest.raises(emb.EmbeddingError, match="1 vectors for 3 texts"):
            emb.embed(["a", "b", "c"])

    def test_each_sub_batch_is_checked(self, monkeypatch):
        override_settings(embed_batch=2)
        monkeypatch.setattr(emb, "_embed_batch", lambda b, m: [[0.0]] * (len(b) - (len(b) == 1)))
        with pytest.raises(emb.EmbeddingError, match="0 vectors for 1 texts"):
            emb.embed(["a", "b", "c"])  # 2 + 1: 2 つ目のバッチだけ不足

    def test_an_exact_count_passes(self, monkeypatch):
        override_settings(embed_batch=2)
        monkeypatch.setattr(emb, "_embed_batch", lambda b, m: [[0.0]] * len(b))
        assert len(emb.embed(["a", "b", "c", "d", "e"])) == 5

    def test_no_texts_is_fine(self):
        assert emb.embed([]) == []


# --- #398: 200 応答の中身の検証 (非 JSON / vectors 欠落 / 件数 / 次元) -------------------------

_GOOD = {"vectors": [[0.1] * 768]}
_BAD_BODIES = {
    "non_json": httpx.Response(200, content=b"<html>502 Bad Gateway</html>"),
    "missing_vectors": httpx.Response(200, json={"detail": "ok"}),
    "not_a_list": httpx.Response(200, json={"vectors": "oops"}),
    "not_an_object": httpx.Response(200, json=[1, 2]),
    "count_mismatch": httpx.Response(200, json={"vectors": [[0.1] * 768, [0.1] * 768]}),
    "wrong_dim": httpx.Response(200, json={"vectors": [[0.1] * 384]}),
    "vector_not_list": httpx.Response(200, json={"vectors": [None]}),
}


@pytest.mark.parametrize("case", sorted(_BAD_BODIES))
@respx.mock
def test_bad_200_from_primary_falls_back(monkeypatch, case):
    override_settings(embed_batch=16, embed_url=PRIMARY_URL, embed_fallback_url=FALLBACK_URL)
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    primary = respx.post(PRIMARY_URL).mock(return_value=_BAD_BODIES[case])
    respx.post(FALLBACK_URL).mock(return_value=httpx.Response(200, json=_GOOD))
    with patch("time.sleep"):
        vecs = emb.embed(["t"])
    assert len(vecs) == 1
    assert primary.call_count == 1  # 不正応答はリトライしない


@pytest.mark.parametrize("case", sorted(_BAD_BODIES))
@respx.mock
def test_bad_200_everywhere_raises_embedding_error_with_clean_url(monkeypatch, case):
    override_settings(embed_batch=16, embed_url=PRIMARY_URL + "?token=SECRET")
    override_settings(embed_fallback_url="")
    monkeypatch.setattr(emb, "EMBED_RETRIES", 3)
    respx.post(PRIMARY_URL).mock(return_value=_BAD_BODIES[case])
    with patch("time.sleep"), pytest.raises(emb.EmbeddingError) as ei:
        emb.embed(["t"])
    assert PRIMARY_URL in str(ei.value)
    assert "SECRET" not in str(ei.value)
