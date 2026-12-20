"""Tests for doc_ingest/core/url_guard.py"""

import io
import ipaddress
import socket
from pathlib import Path

import httpcore
import httpx
import pytest
import respx

from doc_ingest.core import qdrant
from doc_ingest.core.url_guard import (
    MAX_REDIRECTS,
    ResolveError,
    UnsafeURLError,
    _sniff_html_encoding,
    assert_safe_url,
    safe_download,
    safe_get,
)
from tests.conftest import override_settings

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestAssertSafeUrl:
    def test_private_ip_rfc1918_10(self):
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://10.0.0.1/secret")

    def test_private_ip_rfc1918_172(self):
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://172.16.0.1/secret")

    def test_private_ip_rfc1918_192(self):
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://192.168.1.1/admin")

    def test_loopback_ipv4(self):
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://127.0.0.1/")

    def test_loopback_localhost_resolves_to_blocked(self, mocker):
        mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("127.0.0.1", 0))],
        )
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://localhost/")

    def test_link_local(self):
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://169.254.169.254/latest/meta-data/")

    def test_http_scheme_rejected(self):
        with pytest.raises(UnsafeURLError, match="https scheme"):
            assert_safe_url("http://example.com/api")

    def test_ftp_scheme_rejected(self):
        with pytest.raises(UnsafeURLError, match="https scheme"):
            assert_safe_url("ftp://example.com/file")

    def test_no_hostname_rejected(self):
        with pytest.raises(UnsafeURLError, match="no hostname"):
            assert_safe_url("https:///path")

    def test_unresolvable_host_rejected(self, mocker):
        mocker.patch(
            "socket.getaddrinfo",
            side_effect=socket.gaierror("Name or service not known"),
        )
        # 一時的な名前解決の失敗は「安全でない URL」ではない (#420)
        with pytest.raises(ResolveError, match="Cannot resolve") as ei:
            assert_safe_url("https://this-host-does-not-exist.invalid/?token=SECRET")
        assert not isinstance(ei.value, UnsafeURLError)
        assert isinstance(ei.value, httpx.RequestError)
        assert "SECRET" not in str(ei.value)

    def test_public_ip_passes(self, mocker):
        mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("93.184.216.34", 0))],
        )
        assert_safe_url("https://example.com/api")  # should not raise

    def test_public_ip_literal_passes(self, mocker):
        mocker.patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, None, None, None, ("1.1.1.1", 0))],
        )
        assert_safe_url("https://1.1.1.1/")  # should not raise


class TestBlockedAddressRanges:
    """#218: 列挙型のブロックリストから抜けていたアドレス。getaddrinfo の結果で判定する。"""

    @staticmethod
    def _resolve_to(mocker, addr):
        family = socket.AF_INET6 if ":" in addr else socket.AF_INET
        mocker.patch("socket.getaddrinfo", return_value=[(family, None, None, None, (addr, 0))])

    @pytest.mark.parametrize(
        "addr",
        [
            "::ffff:127.0.0.1",  # IPv4-mapped loopback
            "::ffff:169.254.169.254",  # IPv4-mapped metadata
            "::ffff:10.0.0.5",  # IPv4-mapped private
            "::",  # unspecified (Linux では localhost に接続される)
            "0.0.0.0",
            "100.64.0.1",  # CGNAT (Tailscale)
            "100.127.255.254",
            "198.18.0.1",  # benchmark
            "224.0.0.1",  # multicast
            "ff02::1",  # IPv6 multicast
            "240.0.0.1",  # reserved
            "64:ff9b::7f00:1",  # NAT64
            "64:ff9b:1::1",  # NAT64 local-use
            "2002:7f00:1::",  # 6to4 → 127.0.0.1
            "2002:0a00:0001::",  # 6to4 → 10.0.0.1
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",  # Teredo
            "fe80::1",
            "fc00::1",
            "::1",
        ],
    )
    def test_blocked(self, mocker, addr):
        self._resolve_to(mocker, addr)
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://example.com/")

    @pytest.mark.parametrize(
        "addr",
        [
            "93.184.216.34",
            "1.1.1.1",
            "2606:4700:4700::1111",  # public IPv6
            "::ffff:93.184.216.34",  # IPv4-mapped but public
            "2002:5db8:d822::",  # 6to4 → 93.184.216.34 (public)
            "100.63.255.255",  # CGNAT の直前 (公開)
            "100.128.0.1",  # CGNAT の直後 (公開)
        ],
    )
    def test_public_addresses_still_pass(self, mocker, addr):
        self._resolve_to(mocker, addr)
        assert_safe_url("https://example.com/")  # should not raise

    def test_any_blocked_answer_among_several_blocks_the_url(self, mocker):
        """DNS が公開 IP と内部 IP を両方返すとき、1 つでも内部なら拒否する。"""
        mocker.patch(
            "socket.getaddrinfo",
            return_value=[
                (socket.AF_INET, None, None, None, ("93.184.216.34", 0)),
                (socket.AF_INET6, None, None, None, ("::ffff:127.0.0.1", 0, 0, 0)),
            ],
        )
        with pytest.raises(UnsafeURLError, match="blocked"):
            assert_safe_url("https://example.com/")


class TestExternalSsrf:
    """Integration-level: _fetch_source rejects unsafe source URLs."""

    def test_private_url_in_source_is_blocked(self, mocker):
        source = {
            "url": "https://192.168.1.100/internal",
            "type": "external-api",
            "render": False,
            "check_interval": "weekly",
            "tags": [],
            "last_etag": "",
            "last_synced": "",
        }
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=[source])
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.external import sync_external

        sync_external()

        qdrant.upsert.assert_not_called()

    def test_http_url_in_source_is_blocked(self, mocker):
        source = {
            "url": "http://example.com/api",
            "type": "external-api",
            "render": False,
            "check_interval": "weekly",
            "tags": [],
            "last_etag": "",
            "last_synced": "",
        }
        mocker.patch("doc_ingest.ingest.external._load_sources", return_value=[source])
        mocker.patch("doc_ingest.ingest.external._save_sources")
        mocker.patch("doc_ingest.core.qdrant.ids_by_payload", return_value=[])
        mocker.patch("doc_ingest.core.qdrant.upsert")

        from doc_ingest.ingest.external import sync_external

        sync_external()

        qdrant.upsert.assert_not_called()


class TestSafeGet:
    """safe_get() manually follows redirects, re-validating every hop (#149)."""

    @respx.mock
    def test_no_redirect_passes_through(self):
        respx.get("https://example.com/api").mock(return_value=httpx.Response(200, text="ok"))
        resp = safe_get("https://example.com/api")
        assert resp.status_code == 200
        assert resp.text == "ok"

    @respx.mock
    def test_hops_records_redirect_targets(self):
        signed = "https://example.com/d?X-Amz-Signature=S"
        respx.get("https://example.com/p").mock(
            return_value=httpx.Response(302, headers={"location": signed})
        )
        respx.get(signed).mock(return_value=httpx.Response(200, text="ok"))
        hops: list[str] = []
        assert safe_get("https://example.com/p", hops=hops).text == "ok"
        assert hops == [signed]

    @pytest.mark.parametrize(
        ("ctype", "head", "enc"),
        [
            ("text/html", '<meta charset="Shift_JIS">', "shift_jis"),
            (
                "text/html",
                '<meta http-equiv="Content-Type" content="text/html; charset=EUC-JP">',
                "euc_jp",
            ),
            ("text/html", '<meta charset="x-no-such-charset">', "utf-8"),
            # an explicit Content-Type charset wins over the meta tag
            ("text/html; charset=utf-8", '<meta charset="Shift_JIS">', "utf-8"),
        ],
    )
    @respx.mock
    def test_html_charset_from_meta(self, ctype, head, enc):
        body = (f"<html><head>{head}</head><body>日本語</body></html>").encode(enc)
        respx.get("https://example.com/p").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": ctype})
        )
        resp = safe_get("https://example.com/p")
        assert "日本語" in resp.text

    @pytest.mark.parametrize(
        "label", ["rot13", "base64", "utf-7", "utf-16", "utf-32", "unicode_escape", "idna", "hex"]
    )
    @respx.mock
    def test_html_hostile_meta_charset_falls_back_to_utf8(self, label):
        body = f'<meta charset="{label}"><p>日本語</p>'.encode()
        respx.get("https://example.com/p").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": "text/html"})
        )
        resp = safe_get("https://example.com/p")
        assert resp.encoding == "utf-8"
        assert "日本語" in resp.text

    @respx.mock
    def test_html_utf8_bom_without_charset(self):
        body = b"\xef\xbb\xbf<html>\xe6\x97\xa5\xe6\x9c\xac</html>"
        respx.get("https://example.com/p").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": "text/html"})
        )
        assert safe_get("https://example.com/p").text == "<html>日本</html>"

    @pytest.mark.parametrize("bom", [b"\xff\xfe", b"\xfe\xff"], ids=["utf16-le", "utf16-be"])
    @respx.mock
    def test_html_utf16_bom_without_charset(self, bom):
        codec = "utf-16-le" if bom == b"\xff\xfe" else "utf-16-be"
        body = bom + "<html>日本語</html>".encode(codec)
        respx.get("https://example.com/p").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": "text/html"})
        )
        assert safe_get("https://example.com/p").text == "<html>日本語</html>"

    # Direct tests of the charset sniffing branches (#319, #523)
    @pytest.mark.parametrize("bom", [b"\xff\xfe", b"\xfe\xff"], ids=["utf16-le", "utf16-be"])
    def test_sniff_utf16_bom(self, bom):
        assert _sniff_html_encoding("text/html", bom + b"<\x00h\x00") == "utf-16"

    def test_http_equiv_shift_jis_maps_to_cp932(self):
        body = (
            '<html><head><meta http-equiv="Content-Type" '
            'content="text/html; charset=Shift_JIS"></head><body>日本語</body></html>'
        ).encode("cp932")
        assert _sniff_html_encoding("text/html", body) == "cp932"

    def test_meta_beyond_scan_window_is_ignored(self):
        body = b"<html><head>" + b" " * 5000 + b'<meta charset="Shift_JIS"></head></html>'
        assert _sniff_html_encoding("text/html", body) is None

    @pytest.mark.parametrize("ctype", ["text/plain", "application/json", ""])
    def test_non_html_content_type_is_not_sniffed(self, ctype):
        body = b'\xef\xbb\xbf<meta charset="Shift_JIS">'
        assert _sniff_html_encoding(ctype, body) is None

    @respx.mock
    def test_meta_beyond_scan_window_decodes_as_utf8(self):
        body = (
            b"<html><head>"
            + b" " * 5000
            + b'<meta charset="Shift_JIS"></head>'
            + "<body>日本語</body></html>".encode()
        )
        respx.get("https://example.com/p").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": "text/html"})
        )
        assert "日本語" in safe_get("https://example.com/p").text

    @respx.mock
    def test_text_plain_is_not_sniffed(self):
        body = '<meta charset="Shift_JIS">日本語'.encode()
        respx.get("https://example.com/p").mock(
            return_value=httpx.Response(200, content=body, headers={"content-type": "text/plain"})
        )
        assert "日本語" in safe_get("https://example.com/p").text

    @respx.mock
    def test_redirect_to_safe_host_is_followed(self):
        respx.get("https://example.com/old").mock(
            return_value=httpx.Response(302, headers={"location": "https://example.com/new"})
        )
        respx.get("https://example.com/new").mock(return_value=httpx.Response(200, text="moved"))
        resp = safe_get("https://example.com/old")
        assert resp.status_code == 200
        assert resp.text == "moved"

    @respx.mock
    def test_redirect_to_private_ip_is_blocked(self):
        respx.get("https://example.com/redir").mock(
            return_value=httpx.Response(302, headers={"location": "https://192.168.1.1/internal"})
        )
        with pytest.raises(UnsafeURLError, match="blocked"):
            safe_get("https://example.com/redir")

    @respx.mock
    def test_redirect_downgrading_to_http_is_blocked(self):
        respx.get("https://example.com/redir").mock(
            return_value=httpx.Response(302, headers={"location": "http://example.com/plain"})
        )
        with pytest.raises(UnsafeURLError, match="https scheme"):
            safe_get("https://example.com/redir")

    @respx.mock
    def test_redirect_with_no_location_header_is_blocked(self):
        respx.get("https://example.com/redir").mock(return_value=httpx.Response(302))
        with pytest.raises(UnsafeURLError, match="no Location"):
            safe_get("https://example.com/redir")

    @respx.mock
    def test_relative_redirect_location_resolved_against_current_url(self):
        respx.get("https://example.com/a/old").mock(
            return_value=httpx.Response(302, headers={"location": "/a/new"})
        )
        respx.get("https://example.com/a/new").mock(return_value=httpx.Response(200, text="ok"))
        resp = safe_get("https://example.com/a/old")
        assert resp.status_code == 200

    @respx.mock
    def test_redirect_chain_within_limit_succeeds(self):
        respx.get("https://example.com/hop0").mock(
            return_value=httpx.Response(302, headers={"location": "https://example.com/hop1"})
        )
        respx.get("https://example.com/hop1").mock(
            return_value=httpx.Response(302, headers={"location": "https://example.com/hop2"})
        )
        respx.get("https://example.com/hop2").mock(return_value=httpx.Response(200, text="done"))
        resp = safe_get("https://example.com/hop0", max_redirects=3)
        assert resp.text == "done"

    @respx.mock
    def test_chain_of_exactly_max_redirects_succeeds(self):
        """「> 5」の文言どおり、リダイレクト 5 回までは追う(初回リクエストを数えない)。"""
        for i in range(MAX_REDIRECTS):
            respx.get(f"https://example.com/hop{i}").mock(
                return_value=httpx.Response(
                    302, headers={"location": f"https://example.com/hop{i + 1}"}
                )
            )
        respx.get(f"https://example.com/hop{MAX_REDIRECTS}").mock(
            return_value=httpx.Response(200, text="done")
        )
        assert safe_get("https://example.com/hop0").text == "done"

    @respx.mock
    def test_too_many_redirects_raises(self):
        for i in range(MAX_REDIRECTS + 1):
            respx.get(f"https://example.com/hop{i}").mock(
                return_value=httpx.Response(
                    302, headers={"location": f"https://example.com/hop{i + 1}"}
                )
            )
        with pytest.raises(UnsafeURLError, match="too many redirects"):
            safe_get("https://example.com/hop0")


class TestArxivSsrf:
    """ingest_arxiv tech-blog path rejects unsafe URLs."""

    def test_private_blog_url_raises(self):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(UnsafeURLError):
            ingest_arxiv("https://192.168.1.1/blog")

    def test_http_blog_url_raises(self):
        from doc_ingest.ingest.arxiv import ingest_arxiv

        with pytest.raises(UnsafeURLError):
            ingest_arxiv("http://example.com/blog")


class TestSafeDownload:
    """#214: safe_download() は最初の URL も検証し、リダイレクトを各ホップ再検証し、サイズを制限する。"""

    @pytest.fixture(autouse=True)
    def _no_real_network(self):
        """未登録のリクエストは接続せず即失敗させる。ガードが壊れても実ネットワークに出ない。"""
        with respx.mock:
            yield

    @pytest.fixture(autouse=True)
    def _public_dns(self, mocker):
        """名前は公開 IP に解決させる (実 DNS に依存しない)。IP リテラルはそのまま判定される。"""
        real = socket.getaddrinfo

        def fake(host, *a, **kw):
            try:
                import ipaddress

                ipaddress.ip_address(host)
                return real(host, *a, **kw)
            except ValueError:
                return [(socket.AF_INET, None, None, None, ("93.184.216.34", 0))]

        mocker.patch("socket.getaddrinfo", side_effect=fake)

    @staticmethod
    def _dl(url, **kw):
        import io

        buf = io.BytesIO()
        n = safe_download(url, buf, **kw)
        return n, buf.getvalue()

    def test_downloads_the_body(self):
        respx.get("https://example.com/a.pdf").mock(
            return_value=httpx.Response(200, content=b"%PDF-1")
        )
        assert self._dl("https://example.com/a.pdf") == (6, b"%PDF-1")

    @pytest.mark.parametrize(
        "url",
        [
            "https://10.0.0.1/a.pdf",
            "https://169.254.169.254/latest",
            "https://[::ffff:127.0.0.1]/a",
        ],
    )
    def test_first_url_is_validated_before_any_request(self, url):
        with pytest.raises(UnsafeURLError, match="blocked"):
            self._dl(
                url
            )  # 検証より前に接続しようとすれば respx が AllMockedAssertionError で落とす

    def test_plain_http_is_rejected(self):
        with pytest.raises(UnsafeURLError, match="https scheme"):
            self._dl("http://example.com/a.pdf")

    def test_redirect_to_a_private_address_is_blocked_and_not_requested(self):
        respx.get("https://example.com/r").mock(
            return_value=httpx.Response(302, headers={"location": "https://192.168.1.1/internal"})
        )
        internal = respx.get("https://192.168.1.1/internal").mock(
            return_value=httpx.Response(200, content=b"secret")
        )
        with pytest.raises(UnsafeURLError, match="blocked"):
            self._dl("https://example.com/r")
        assert not internal.called

    def test_redirect_chain_to_a_safe_host_is_followed(self):
        respx.get("https://example.com/old").mock(
            return_value=httpx.Response(301, headers={"location": "/new.pdf"})
        )
        respx.get("https://example.com/new.pdf").mock(
            return_value=httpx.Response(200, content=b"ok")
        )
        assert self._dl("https://example.com/old") == (2, b"ok")

    def test_too_many_redirects(self):
        respx.get(url__regex=r"https://example\.com/.*").mock(
            return_value=httpx.Response(302, headers={"location": "https://example.com/loop"})
        )
        with pytest.raises(UnsafeURLError, match="too many redirects"):
            self._dl("https://example.com/start")

    def test_redirect_without_location_is_rejected(self):
        respx.get("https://example.com/r").mock(return_value=httpx.Response(302))
        with pytest.raises(UnsafeURLError, match="no Location"):
            self._dl("https://example.com/r")

    def test_declared_content_length_over_the_limit_is_rejected_before_reading(self):
        respx.get("https://example.com/big").mock(
            return_value=httpx.Response(
                200, headers={"content-length": "1000"}, content=b"x" * 1000
            )
        )
        import io

        buf = io.BytesIO()
        with pytest.raises(UnsafeURLError, match="too large"):
            safe_download("https://example.com/big", buf, max_bytes=100)
        assert buf.getvalue() == b""  # 1 バイトも書いていない

    def test_streamed_body_over_the_limit_is_cut_off_without_a_content_length(self):
        """Content-Length が無い / 嘘でも、受信バイト数で止める。"""

        def chunks():
            for _ in range(50):
                yield b"x" * 10

        respx.get("https://example.com/stream").mock(
            return_value=httpx.Response(200, content=chunks())
        )
        import io

        buf = io.BytesIO()
        with pytest.raises(UnsafeURLError, match="exceeds"):
            safe_download("https://example.com/stream", buf, max_bytes=100)
        assert len(buf.getvalue()) <= 100

    def test_one_byte_over_the_limit_is_cut_off_in_the_stream_check(self):
        """境界: ちょうど 100 は通り、101 は止まる。Content-Length の無い (チャンク) 応答で検査する。"""
        import io

        def body(n):
            def gen():
                for _ in range(n):
                    yield b"x"

            return gen()

        respx.get("https://example.com/b100").mock(
            return_value=httpx.Response(200, content=body(100))
        )
        respx.get("https://example.com/b101").mock(
            return_value=httpx.Response(200, content=body(101))
        )
        assert safe_download("https://example.com/b100", io.BytesIO(), max_bytes=100) == 100
        with pytest.raises(UnsafeURLError, match="exceeds"):
            safe_download("https://example.com/b101", io.BytesIO(), max_bytes=100)

    def test_redirect_limit_bounds_the_number_of_requests(self):
        route = respx.get(url__regex=r"https://example\.com/.*").mock(
            return_value=httpx.Response(302, headers={"location": "https://example.com/loop"})
        )
        with pytest.raises(UnsafeURLError, match="too many redirects"):
            self._dl("https://example.com/start")
        assert (
            route.call_count == MAX_REDIRECTS + 1
        )  # 初回 + リダイレクト MAX_REDIRECTS 回。それ以上は取りに行かない

    def test_a_chain_of_exactly_the_redirect_limit_succeeds(self):
        for n in range(MAX_REDIRECTS):
            respx.get(f"https://example.com/h{n}").mock(
                return_value=httpx.Response(
                    302, headers={"location": f"https://example.com/h{n + 1}"}
                )
            )
        respx.get(f"https://example.com/h{MAX_REDIRECTS}").mock(
            return_value=httpx.Response(200, content=b"end")
        )
        assert self._dl("https://example.com/h0") == (3, b"end")

    def test_body_exactly_at_the_limit_is_accepted(self):
        respx.get("https://example.com/edge").mock(
            return_value=httpx.Response(200, content=b"x" * 100)
        )
        assert self._dl("https://example.com/edge", max_bytes=100)[0] == 100

    def test_http_error_status_propagates(self):
        respx.get("https://example.com/missing").mock(return_value=httpx.Response(404))
        with pytest.raises(httpx.HTTPStatusError):
            self._dl("https://example.com/missing")

    def test_default_limit_is_50_mib_and_overridable_by_env(self):
        from doc_ingest.core.config import load_settings

        assert load_settings({}).max_download_bytes == 50 * 1024 * 1024
        assert load_settings({"MAX_DOWNLOAD_BYTES": "1234"}).max_download_bytes == 1234


class TestSafeGetBodyLimit:
    """#224: safe_get は本文を全量メモリに読んでいた。ストリームで読み、上限 (展開後) を超えたら拒否する。"""

    @pytest.fixture(autouse=True)
    def _no_real_network(self):
        with respx.mock:
            yield

    @pytest.fixture
    def public_dns(self, mocker):
        """ホスト名は公開 IP に解決し、IP リテラルはそのまま判定させる (内部アドレスを公開扱いにしない)。"""
        import ipaddress
        import socket

        def fake(host, *a, **kw):
            try:
                ipaddress.ip_address(host)
                addr = host
            except ValueError:
                addr = "93.184.216.34"
            return [(socket.AF_INET, None, None, None, (addr, 0))]

        return mocker.patch("socket.getaddrinfo", side_effect=fake)

    @staticmethod
    def _stream(n, chunk=1):
        def gen():
            for _ in range(n):
                yield b"x" * chunk

        return gen()

    def test_a_declared_content_length_over_the_limit_is_refused(self):
        respx.get("https://example.com/big").mock(
            return_value=httpx.Response(
                200, headers={"content-length": "1000"}, content=b"x" * 1000
            )
        )
        with pytest.raises(UnsafeURLError, match="too large"):
            safe_get("https://example.com/big", max_bytes=100)

    def test_a_chunked_body_without_content_length_is_cut_off(self):
        respx.get("https://example.com/s").mock(
            return_value=httpx.Response(200, content=self._stream(500))
        )
        with pytest.raises(UnsafeURLError, match="exceeds"):
            safe_get("https://example.com/s", max_bytes=100)

    def test_the_boundary_exactly_at_the_limit_passes_and_one_over_fails(self):
        respx.get("https://example.com/b100").mock(
            return_value=httpx.Response(200, content=self._stream(100))
        )
        respx.get("https://example.com/b101").mock(
            return_value=httpx.Response(200, content=self._stream(101))
        )
        assert len(safe_get("https://example.com/b100", max_bytes=100).content) == 100
        with pytest.raises(UnsafeURLError, match="exceeds"):
            safe_get("https://example.com/b101", max_bytes=100)

    def test_a_small_gzip_body_that_expands_past_the_limit_is_refused(self):
        """圧縮後は小さいが展開すると巨大 (zip 爆弾)。展開後のバイト数で数える。"""
        import gzip

        packed = gzip.compress(b"A" * 100_000)
        assert len(packed) < 1000  # 圧縮後は小さい
        respx.get("https://example.com/bomb").mock(
            return_value=httpx.Response(200, headers={"content-encoding": "gzip"}, content=packed)
        )
        with pytest.raises(UnsafeURLError, match="exceeds"):
            safe_get("https://example.com/bomb", max_bytes=10_000)

    def test_a_gzip_body_within_the_limit_is_returned_decoded_exactly_once(self):
        """再構築した Response が、展開済みの本文をもう一度展開しようとして壊れない。"""
        import gzip

        respx.get("https://example.com/gz").mock(
            return_value=httpx.Response(
                200,
                headers={"content-encoding": "gzip", "content-type": "text/plain; charset=utf-8"},
                content=gzip.compress("日本語の本文".encode()),
            )
        )
        resp = safe_get("https://example.com/gz")
        assert resp.text == "日本語の本文"
        assert "content-encoding" not in resp.headers  # 二重展開させない

    def test_the_default_limit_applies_when_max_bytes_is_not_given(self, monkeypatch):
        """呼び出し側が max_bytes を指定しなくても、共通の既定値 (MAX_DOWNLOAD_BYTES) が効く。
        既定の 50MiB は試せないので、モジュールの値を小さくして確かめる。"""
        override_settings(max_download_bytes=100)
        respx.get("https://example.com/small").mock(
            return_value=httpx.Response(200, content=b"x" * 100)
        )
        respx.get("https://example.com/over").mock(
            return_value=httpx.Response(200, content=b"x" * 101)
        )
        assert len(safe_get("https://example.com/small").content) == 100
        with pytest.raises(UnsafeURLError):
            safe_get("https://example.com/over")  # max_bytes を渡していない

    def test_an_explicit_max_bytes_overrides_the_default(self, monkeypatch):
        override_settings(max_download_bytes=10)
        respx.get("https://example.com/m").mock(return_value=httpx.Response(200, content=b"x" * 50))
        assert len(safe_get("https://example.com/m", max_bytes=100).content) == 50

    def test_the_response_keeps_what_callers_use(self):
        respx.get("https://example.com/r").mock(
            return_value=httpx.Response(
                404, headers={"etag": '"abc"', "content-type": "text/html"}, content=b"nope"
            )
        )
        resp = safe_get("https://example.com/r")
        assert resp.status_code == 404 and resp.headers["etag"] == '"abc"'
        assert resp.is_success is False and resp.text == "nope"
        assert str(resp.url) == "https://example.com/r"
        with pytest.raises(httpx.HTTPStatusError):
            resp.raise_for_status()

    def test_redirects_are_still_followed_and_validated(self, public_dns):
        respx.get("https://example.com/old").mock(
            return_value=httpx.Response(301, headers={"location": "/new"})
        )
        respx.get("https://example.com/new").mock(
            return_value=httpx.Response(200, content=b"moved")
        )
        assert safe_get("https://example.com/old").content == b"moved"
        respx.get("https://example.com/evil").mock(
            return_value=httpx.Response(302, headers={"location": "https://192.168.1.1/x"})
        )
        with pytest.raises(UnsafeURLError, match="blocked"):
            safe_get("https://example.com/evil")

    def test_the_limit_applies_to_the_final_hop_not_the_redirect_body(self, public_dns):
        respx.get("https://example.com/a").mock(
            return_value=httpx.Response(302, headers={"location": "/b"}, content=b"r" * 500)
        )
        respx.get("https://example.com/b").mock(return_value=httpx.Response(200, content=b"x" * 50))
        assert len(safe_get("https://example.com/a", max_bytes=100).content) == 50


class TestNotModified:
    """#369: 304 は Location を持たない。redirect 扱いにせず、そのまま返す (sync の ETag 一致)。"""

    @pytest.fixture(autouse=True)
    def _isolated(self, mocker):
        with respx.mock:
            real = socket.getaddrinfo

            def fake(host, *a, **kw):
                try:
                    return real(host, *a, **kw) if ipaddress.ip_address(host) else []
                except ValueError:
                    return [(socket.AF_INET, None, None, None, ("93.184.216.34", 0))]

            mocker.patch("socket.getaddrinfo", side_effect=fake)
            yield

    def test_safe_get_returns_304_as_is(self):
        route = respx.get("https://example.com/doc").mock(return_value=httpx.Response(304))
        resp = safe_get("https://example.com/doc", headers={"If-None-Match": '"x"'})
        assert resp.status_code == 304
        assert route.call_count == 1
        assert route.calls.last.request.headers["if-none-match"] == '"x"'

    def test_safe_download_does_not_treat_304_as_a_redirect(self):
        # safe_download は非 2xx を HTTPStatusError にする。304 は redirect 例外ではなくそちらへ行く。
        respx.get("https://example.com/doc").mock(return_value=httpx.Response(304))
        with pytest.raises(httpx.HTTPStatusError) as ei:
            safe_download("https://example.com/doc", io.BytesIO(), headers={"If-None-Match": '"x"'})
        assert ei.value.response.status_code == 304

    @pytest.mark.parametrize("status", [301, 302, 307, 308])
    def test_redirects_with_location_are_still_followed(self, status):
        respx.get("https://example.com/old").mock(
            return_value=httpx.Response(status, headers={"location": "/new"})
        )
        respx.get("https://example.com/new").mock(return_value=httpx.Response(200, content=b"ok"))
        assert safe_get("https://example.com/old").content == b"ok"
        buf = io.BytesIO()
        assert safe_download("https://example.com/old", buf) == 2 and buf.getvalue() == b"ok"

    def test_a_redirect_with_location_is_still_revalidated(self):
        respx.get("https://example.com/evil").mock(
            return_value=httpx.Response(302, headers={"location": "https://192.168.1.1/x"})
        )
        with pytest.raises(UnsafeURLError, match="blocked"):
            safe_get("https://example.com/evil")


def _addr(ip):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    return (family, socket.SOCK_STREAM, 6, "", (ip, 443))


class TestDnsRebinding:
    """#224: 検証した後に DNS が内部アドレスへ変わっても、そこへは接続しない。"""

    def test_connect_to_a_name_that_now_resolves_private_is_refused(self, mocker):
        from doc_ingest.core.url_guard import _PinnedBackend

        mocker.patch("socket.getaddrinfo", return_value=[_addr("169.254.169.254")])
        base = mocker.patch("httpcore.SyncBackend.connect_tcp")

        with pytest.raises(UnsafeURLError, match="blocked"):
            _PinnedBackend().connect_tcp("rebind.example", 443)

        base.assert_not_called()

    def test_a_name_with_one_private_record_is_refused(self, mocker):
        from doc_ingest.core.url_guard import _PinnedBackend

        mocker.patch("socket.getaddrinfo", return_value=[_addr("93.184.216.34"), _addr("10.0.0.5")])
        base = mocker.patch("httpcore.SyncBackend.connect_tcp")

        with pytest.raises(UnsafeURLError, match="blocked"):
            _PinnedBackend().connect_tcp("mixed.example", 443)

        base.assert_not_called()

    def test_connect_timeout_on_one_address_falls_through_to_the_next(self, mocker):
        """ConnectTimeout は ConnectError の派生でない。AAAA が黒穴でも IPv4 を試す。"""
        from doc_ingest.core.url_guard import _PinnedBackend

        mocker.patch(
            "socket.getaddrinfo",
            return_value=[_addr("2606:2800:220:1:248:1893:25c8:1946"), _addr("93.184.216.34")],
        )
        base = mocker.patch(
            "httpcore.SyncBackend.connect_tcp",
            side_effect=[httpcore.ConnectTimeout("blackhole"), "stream"],
        )

        assert _PinnedBackend().connect_tcp("example.com", 443, 5.0) == "stream"
        assert base.call_count == 2

    def test_connects_to_the_validated_address_not_the_name(self, mocker):
        from doc_ingest.core.url_guard import _PinnedBackend

        mocker.patch("socket.getaddrinfo", return_value=[_addr("93.184.216.34")])
        base = mocker.patch("httpcore.SyncBackend.connect_tcp", return_value="stream")

        assert _PinnedBackend().connect_tcp("example.com", 443, 5.0) == "stream"

        assert base.call_args.args[:2] == ("93.184.216.34", 443)

    def test_falls_back_to_the_next_validated_address(self, mocker):
        import httpcore

        from doc_ingest.core.url_guard import _PinnedBackend

        mocker.patch(
            "socket.getaddrinfo", return_value=[_addr("93.184.216.34"), _addr("93.184.216.35")]
        )
        base = mocker.patch(
            "httpcore.SyncBackend.connect_tcp", side_effect=[httpcore.ConnectError("down"), "ok"]
        )

        assert _PinnedBackend().connect_tcp("example.com", 443) == "ok"

        assert [c.args[0] for c in base.call_args_list] == ["93.184.216.34", "93.184.216.35"]

    def test_download_is_refused_when_dns_changes_after_the_check(self, mocker):
        """assert_safe_url は公開 IP を見て通し、接続時の再解決は内部 IP を返す。"""
        answers = iter([[_addr("93.184.216.34")], [_addr("127.0.0.1")], [_addr("127.0.0.1")]])
        mocker.patch("socket.getaddrinfo", side_effect=lambda *a, **k: next(answers))
        base = mocker.patch("httpcore.SyncBackend.connect_tcp")

        with pytest.raises(UnsafeURLError, match="blocked"):
            safe_download("https://rebind.example/x", io.BytesIO())

        base.assert_not_called()

    def test_environment_proxy_is_not_used(self, monkeypatch):
        """プロキシ経由だと DNS 解決を検証できない。"""
        from doc_ingest.core.url_guard import _client

        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")

        with _client(5) as client:
            assert not client._mounts

    def test_client_fails_when_backend_attribute_is_missing(self, mocker):
        """httpcore が属性名を変えたら、黙ってピン留めが外れずに例外になる。"""
        from types import SimpleNamespace

        from doc_ingest.core.url_guard import _client

        mocker.patch("httpx.HTTPTransport", return_value=SimpleNamespace(_pool=SimpleNamespace()))

        with pytest.raises(RuntimeError, match="DNS pinning"):
            _client(5)

    def test_client_installs_pinned_backend(self):
        from doc_ingest.core.url_guard import _client, _PinnedBackend

        with _client(5) as client:
            assert isinstance(client._transport._pool._network_backend, _PinnedBackend)

    def test_duplicate_records_are_tried_once(self, mocker):
        import httpcore

        from doc_ingest.core.url_guard import _PinnedBackend

        mocker.patch("socket.getaddrinfo", return_value=[_addr("93.184.216.34")] * 3)
        base = mocker.patch(
            "httpcore.SyncBackend.connect_tcp", side_effect=httpcore.ConnectError("down")
        )

        with pytest.raises(httpcore.ConnectError):
            _PinnedBackend().connect_tcp("example.com", 443)

        assert base.call_count == 1


def test_strip_url_drops_query_and_fragment():
    from doc_ingest.core.url_guard import strip_url

    assert strip_url("https://a.example/p/x.pdf?sig=SECRET&x=1#frag") == "https://a.example/p/x.pdf"
    assert strip_url("https://a.example:8443/p") == "https://a.example:8443/p"
    assert strip_url("https://a.example") == "https://a.example"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://user:pass@a.example/p", "https://a.example/p"),
        ("https://user:pass@a.example:8443/p?t=S#f", "https://a.example:8443/p"),
        ("https://user@a.example/p", "https://a.example/p"),  # パスワード無し
        ("https://:pass@a.example/p", "https://a.example/p"),  # ユーザー名が空
        ("https://U:P@A.Example/p", "https://A.Example/p"),  # 大文字ホストは保つ
        ("https://u:p@[::1]:8443/p", "https://[::1]:8443/p"),  # IPv6 のブラケット・ポート
        ("https://a%40b:p%40ss@a.example/p", "https://a.example/p"),  # %40 を含む userinfo
        ("https://u:p@a@b.example/p", "https://b.example/p"),  # userinfo 内の生の @ は最後で分割
        (
            "https://a.example/p@x?e=u@v#f@g",
            "https://a.example/p@x",
        ),  # path の @ は userinfo でない
        ("https://a.example/p%40x", "https://a.example/p%40x"),
        ("https:///p", "https:///p"),  # ホストが空
        ("https://u:p@/p", "https:///p"),  # userinfo だけでホストが空
    ],
)
def test_strip_url_drops_userinfo(url, expected):
    from doc_ingest.core.url_guard import strip_url

    assert strip_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://u:p@a.example\\@evil/p",
        "https://a.example\\@evil/p",
        "https://u:p@a.example\\@evil:8443/p?t=S#f",
    ],
)
def test_strip_url_backslash_netloc_matches_connect_host(url):
    """`\\` を含む netloc でも、表示ホストは検査 (urlsplit) と接続 (httpx) のホストと一致する (#385)。"""
    from urllib.parse import urlsplit

    from doc_ingest.core.url_guard import strip_url

    out = strip_url(url)
    assert urlsplit(out).hostname == urlsplit(url).hostname == httpx.URL(url).host
    assert "@" not in out
    assert "u:p" not in out
    assert "t=S" not in out


def test_backslash_host_without_at_is_rejected():
    with pytest.raises(UnsafeURLError):
        assert_safe_url("https://a.example\\b/p")


def test_unsafe_url_error_does_not_leak_userinfo():
    with pytest.raises(UnsafeURLError) as ei:
        assert_safe_url("http://user:SECRETPW@a.example/p")
    assert "SECRETPW" not in str(ei.value) and "user" not in str(ei.value)


def test_describe_http_error_does_not_leak_userinfo():
    from doc_ingest.core.url_guard import describe_http_error

    url = "https://user:SECRETPW@a.example/p?t=TOKEN"
    exc = httpx.HTTPStatusError(
        "boom", request=httpx.Request("GET", url), response=httpx.Response(404)
    )
    out = describe_http_error(exc)
    assert "SECRETPW" not in out and "TOKEN" not in out and "a.example/p" in out


def test_arxiv_does_not_import_ingest_pdf():
    import subprocess
    import sys

    code = "import sys, doc_ingest.ingest.arxiv; sys.exit(1 if 'doc_ingest.ingest.pdf' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
