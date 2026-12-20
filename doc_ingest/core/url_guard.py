"""URL safety guard: reject non-HTTPS and private/reserved addresses."""

import codecs
import ipaddress
import re
import socket
from collections.abc import Callable, Iterator
from typing import BinaryIO, TypeVar
from urllib.parse import urljoin, urlparse, urlsplit, urlunsplit

import httpcore
import httpx

from doc_ingest.core.config import get_settings

MAX_REDIRECTS = 5

_T = TypeVar("_T")

# NAT64 (RFC 6052 / 8215): 内部の IPv4 を埋め込んで到達できる。is_global が True を返すので別に拒否する。
_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))


def has_secret_part(url: str) -> bool:
    """True when the URL has a query or userinfo (``strip_url`` drops both as secrets)."""
    u = urlsplit(url)
    return bool(u.query) or "@" in u.netloc


# 共有リンク型の区間 (/s/<token>/..., /index.php/s/<token>/...)。位置は問わない
_SHARE_PREFIXES = frozenset({"s", "share", "shared"})
# トークンらしい区間: 20 字以上の英数字と -_ だけで、英字と数字の両方を含む ('.' を含む名前は除く)
_TOKEN_SEGMENT = re.compile(r"[A-Za-z0-9_-]{20,}")


def has_token_path(url: str) -> bool:
    """True when the path looks like a share link that carries its token in the path.

    ``/s/<x>``, ``/share/<x>``, ``/shared/<x>`` (at any position, e.g. ``/index.php/s/<x>``) or a
    segment of 20+ characters made of letters and digits (both present), e.g.
    ``/files/Xk3j9Zq2LmN8vB4tR7yW/paper.pdf``. A ``-``-separated slug whose pieces are all plain
    lowercase words or numbers (``introducing-claude-3-5-sonnet``) is not a token. A heuristic: it
    can miss a token of unknown shape, and a long mixed id may be treated as private (safe side).
    """
    segments = [s for s in urlsplit(url).path.split("/") if s]
    if any(seg.lower() in _SHARE_PREFIXES for seg in segments[:-1]):
        return True
    for seg in segments:
        if (
            _TOKEN_SEGMENT.fullmatch(seg)
            and any(c.isdigit() for c in seg)
            and any(c.isalpha() for c in seg)
            and not _is_word_slug(seg)
        ):
            return True
    return False


def _is_word_slug(seg: str) -> bool:
    """True for a ``-`` slug made only of lowercase words (<= 15 letters) and numbers."""
    pieces = seg.split("-")
    if len(pieces) < 3:
        return False
    return all(
        p.isdigit() or (p.isascii() and p.isalpha() and p.islower() and len(p) <= 15)
        for p in pieces
    )


def is_private_url(url: str) -> bool:
    """True when the URL must not be sent to Anthropic: query, userinfo or a token in the path."""
    return has_secret_part(url) or has_token_path(url)


def strip_url(url: str) -> str:
    """Drop userinfo, query and fragment (credentials, signed-URL tokens) before logging or storing.

    For display only: never fetch or key on the result, the original URL carries the credentials.
    The host part is kept as written (case, IPv6 brackets, port); only what precedes the last
    ``@`` of the netloc is removed.
    """
    u = urlsplit(url)
    return urlunsplit((u.scheme, u.netloc.rpartition("@")[2], u.path, "", ""))


def log_url(url: str) -> str:
    """``strip_url`` for log lines, with the path replaced by ``/<redacted>`` when it carries a token.

    A public URL is shown exactly as ``strip_url`` shows it. Display only, like ``strip_url``.
    """
    shown = strip_url(url)
    if not has_token_path(shown):
        return shown
    u = urlsplit(shown)
    return urlunsplit((u.scheme, u.netloc, "/<redacted>", "", ""))


def describe_http_error(exc: httpx.HTTPStatusError) -> str:
    """One-line text for an HTTP status error with the URL shown as ``log_url`` shows it.

    ``str(exc)`` embeds the full request URL, so a signed URL's token (query or path) would reach
    stderr / cron logs.
    """
    resp = exc.response
    return f"HTTP {resp.status_code} {resp.reason_phrase}: {log_url(str(exc.request.url))}"


def _blocked_reason(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    """Why *ip* must not be fetched, or None if it is a public unicast address.

    An allow-list on ``is_global`` instead of a hand-written CIDR deny-list: private, loopback,
    link-local, CGNAT (100.64/10), benchmark (198.18/15), documentation, ... are all non-global.
    IPv6 forms that carry an IPv4 address are unwrapped so ``::ffff:127.0.0.1`` is judged as
    127.0.0.1; tunnels (Teredo, NAT64) are refused outright.
    """
    if isinstance(ip, ipaddress.IPv6Address):
        for embedded in (ip.ipv4_mapped, ip.sixtofour):
            if embedded is not None:
                return _blocked_reason(embedded)
        if ip.teredo is not None:
            return "Teredo tunnel"
        if any(ip in net for net in _NAT64):
            return "NAT64"
    if ip.is_multicast:
        return "multicast"
    if ip.is_unspecified:
        return "unspecified"
    if ip.is_reserved:
        return "reserved"
    if not ip.is_global:
        return "non-public (private/loopback/link-local/shared/benchmark)"
    return None


class UnsafeURLError(ValueError):
    pass


class ResolveError(httpx.ConnectError):
    """Name resolution failed (``getaddrinfo`` raised ``gaierror``).

    Deliberately not an ``UnsafeURLError``: a DNS failure says nothing about whether the URL is
    safe and is often transient. As an ``httpx.RequestError`` it is retried like any other
    network error and handled by the CLI's ``RequestError`` branch (#420).
    """


def _safe_addresses(hostname: str, port: int | None = None) -> list[str]:
    """Resolve *hostname* and return its addresses, raising UnsafeURLError if any is blocked.

    Raises ResolveError (not UnsafeURLError) when the name cannot be resolved.

    Every address must be public: a name with one public and one private record is refused,
    since the connection could be made to either.
    """
    if "\\" in hostname:
        # 不正なホスト名は解決失敗 (リトライ対象の ResolveError) にせず、安全でない URL として拒否する (#385)
        raise UnsafeURLError(f"Invalid hostname {hostname!r}")
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ResolveError(f"Cannot resolve {hostname!r}: {exc}") from exc
    addresses: list[str] = []
    for *_, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        reason = _blocked_reason(ip)
        if reason is not None:
            raise UnsafeURLError(f"{hostname!r} resolves to blocked address {ip} ({reason})")
        if sockaddr[0] not in addresses:
            addresses.append(sockaddr[0])
    return addresses


def assert_safe_url(url: str) -> None:
    """Raise UnsafeURLError if url is not HTTPS or resolves to a private address."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise UnsafeURLError(f"URL must use https scheme: {strip_url(url)!r}")
    hostname = parsed.hostname
    if not hostname:
        raise UnsafeURLError(f"URL has no hostname: {strip_url(url)!r}")
    try:
        _safe_addresses(hostname)
    except UnsafeURLError as exc:
        raise UnsafeURLError(f"{exc}: {strip_url(url)!r}") from exc
    except ResolveError as exc:
        raise ResolveError(f"{exc}: {strip_url(url)!r}") from exc


class _PinnedBackend(httpcore.SyncBackend):
    """Connect only to addresses that were validated at connect time (DNS rebinding, #224).

    ``assert_safe_url`` resolves the name once and httpx resolves it again when it connects, so a
    DNS server that answers a public address first and a private one second (TTL 0) passes the
    check and is then fetched. Resolving, validating and connecting in one place closes that gap;
    TLS still verifies the certificate against the original hostname.
    """

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        last: Exception | None = None
        for ip in _safe_addresses(host, port):
            try:
                return super().connect_tcp(ip, port, timeout, local_address, socket_options)
            except (
                httpcore.ConnectError,
                httpcore.ConnectTimeout,
            ) as exc:  # AAAA が黒穴でも次を試す
                last = exc
        raise last or UnsafeURLError(f"{host!r} has no address")


def _client(timeout: float) -> httpx.Client:
    """An httpx client that cannot be steered to a non-public address by DNS.

    Passing *transport* explicitly also makes httpx ignore ``HTTPS_PROXY``: through a proxy the
    connection goes to the proxy and the proxy does the DNS lookup, which this guard cannot check.
    """
    transport = httpx.HTTPTransport()
    # httpx has no public hook for this. If a newer httpx/httpcore renames the attribute, a plain
    # assignment would silently create a new one and drop the pinning, so fail loudly instead.
    pool = getattr(transport, "_pool", None)
    if not hasattr(pool, "_network_backend"):
        raise RuntimeError(
            "httpx/httpcore internals changed: DNS pinning cannot be installed (_network_backend)"
        )
    pool._network_backend = _PinnedBackend()
    return httpx.Client(transport=transport, timeout=timeout)


def _capped_chunks(resp: httpx.Response, limit: int, url: str) -> Iterator[bytes]:
    """Yield the decoded body of a streaming *resp*, refusing to go past *limit* bytes.

    The limit is checked against ``Content-Length`` up front and against the **decoded** stream
    as it arrives, so a missing or lying header — or a small gzip body that expands to gigabytes —
    cannot bypass it.
    """
    declared = resp.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise UnsafeURLError(f"response too large ({declared} bytes > {limit}): {strip_url(url)!r}")
    written = 0
    for chunk in resp.iter_bytes():
        written += len(chunk)
        if written > limit:
            raise UnsafeURLError(f"response exceeds {limit} bytes: {strip_url(url)!r}")
        yield chunk


# 本文を読み込み済みの Response に作り直すとき、元のエンコード関連のヘッダは外す
# (本文は展開済み。残すと Response が二重に展開しようとして壊れる)。
_BODY_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}


_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
_META_CHARSET = re.compile(
    rb"<meta\b[^>]*?charset\s*=\s*[\"']?\s*([A-Za-z0-9_.:\-]+)", re.IGNORECASE
)
_META_SCAN_BYTES = 4096

# meta から採ってよい charset(HTML 仕様のラベル)。codecs.lookup に通る名前を何でも採ると、
# 悪意あるサーバーが rot13/base64/utf-7 等を指定して .text を例外や文字化けにできる。
_CHARSET_ALLOWLIST: dict[str, str] = {
    "utf-8": "utf-8",
    "utf8": "utf-8",
    "shift_jis": "cp932",
    "shift-jis": "cp932",
    "sjis": "cp932",
    "x-sjis": "cp932",
    "windows-31j": "cp932",
    "ms_kanji": "cp932",
    "euc-jp": "euc_jp",
    "x-euc-jp": "euc_jp",
    "iso-2022-jp": "iso2022_jp",
    "gbk": "gbk",
    "gb2312": "gbk",
    "gb18030": "gb18030",
    "big5": "big5",
    "euc-kr": "euc_kr",
    "koi8-r": "koi8_r",
    "koi8-u": "koi8_u",
    **{f"iso-8859-{n}": f"iso8859_{n}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15)},
    **{f"windows-{n}": f"cp{n}" for n in range(1250, 1259)},
}


def _sniff_html_encoding(content_type: str, body: bytes) -> str | None:
    """Encoding for an HTML body whose Content-Type has no charset, else ``None`` (#319).

    Looks at a BOM, then ``<meta charset=...>`` / ``<meta http-equiv=Content-Type content="...;
    charset=...">`` in the first bytes. An unknown charset name falls back to UTF-8.
    """
    ctype = content_type.lower()
    if "charset=" in ctype or "html" not in ctype:
        return None
    for bom, name in _BOMS:
        if body.startswith(bom):
            return name
    m = _META_CHARSET.search(body[:_META_SCAN_BYTES])
    if not m:
        return None
    label = m.group(1).decode("ascii", "ignore").strip().strip("\"'").lower()
    return _CHARSET_ALLOWLIST.get(label, "utf-8")


def _follow_redirects(
    url: str,
    handle: Callable[[httpx.Response, str], _T],
    *,
    headers: dict | None,
    timeout: float,
    max_redirects: int,
    hops: list[str] | None = None,
) -> _T:
    """GET *url*, following redirects by hand and re-validating every hop.

    When *hops* is given, each redirect target URL (unstripped) is appended to it (#424).

    *handle(resp, current_url)* is called with the open streaming response of the first
    non-redirect reply and its result is returned. The first *url* is not validated here.
    """
    current = url
    for _ in range(max_redirects + 1):  # 初回リクエスト + 追跡できるリダイレクト max_redirects 回
        with (
            _client(timeout) as client,
            client.stream("GET", current, headers=headers, follow_redirects=False) as resp,
        ):
            # 304 (If-None-Match の一致) は Location の無い通常応答。redirect 扱いにしない (#369)
            if resp.is_redirect and resp.status_code != 304:
                location = resp.headers.get("location")
                if not location:
                    raise UnsafeURLError(
                        f"redirect with no Location header: {strip_url(current)!r}"
                    )
                next_url = urljoin(current, location)
                assert_safe_url(next_url)
                if hops is not None:
                    hops.append(next_url)
                current = next_url
                continue
            return handle(resp, current)
    raise UnsafeURLError(f"too many redirects (> {max_redirects}) starting from {strip_url(url)!r}")


def safe_get(
    url: str,
    *,
    headers: dict | None = None,
    timeout: float = 30,
    max_redirects: int = MAX_REDIRECTS,
    max_bytes: int | None = None,
    hops: list[str] | None = None,
) -> httpx.Response:
    """GET *url* with manually-followed, re-validated redirects and a body size limit.

    ``httpx``'s built-in ``follow_redirects=True`` only validates the
    starting URL — a redirect response's ``Location`` is never checked, so a
    URL that passed ``assert_safe_url`` at call time can still redirect the
    request to a private address or metadata endpoint (#149). This calls
    ``assert_safe_url`` on every redirect hop before following it.

    The body is streamed and refused past *max_bytes* (default ``MAX_DOWNLOAD_BYTES``,
    decoded size) instead of being read whole into memory (#224). Raises
    :class:`UnsafeURLError` when it is exceeded. Non-2xx responses are returned, not raised.

    If *hops* is a list, every redirect target followed is appended to it (#481, as in
    :func:`safe_download`).

    Does not itself validate *url* — call ``assert_safe_url(url)`` first if
    *url* is not already trusted.
    """
    limit = get_settings().max_download_bytes if max_bytes is None else max_bytes

    def build(resp: httpx.Response, current: str) -> httpx.Response:
        body = b"".join(_capped_chunks(resp, limit, current))
        kept = [(k, v) for k, v in resp.headers.multi_items() if k.lower() not in _BODY_HEADERS]
        out = httpx.Response(resp.status_code, headers=kept, content=body, request=resp.request)
        enc = _sniff_html_encoding(resp.headers.get("content-type", ""), body)
        if enc:
            out.encoding = enc
            try:
                out.text  # noqa: B018 - 呼び出し側の .text が例外にならないことの確認
            except (ValueError, LookupError, TypeError, AssertionError):
                out.encoding = "utf-8"
        return out

    return _follow_redirects(
        url, build, headers=headers, timeout=timeout, max_redirects=max_redirects, hops=hops
    )


def safe_download(
    url: str,
    fileobj: BinaryIO,
    *,
    headers: dict | None = None,
    timeout: float = 60,
    max_bytes: int | None = None,
    max_redirects: int = MAX_REDIRECTS,
    hops: list[str] | None = None,
) -> int:
    """Stream *url* into *fileobj* and return the number of bytes written.

    Unlike :func:`safe_get` this validates the **first** URL too (it is the trust boundary for
    user-supplied URLs), re-validates every redirect hop, and stops once more than *max_bytes*
    (default ``MAX_DOWNLOAD_BYTES``) have been received — checked against ``Content-Length``
    up front and against the decoded stream, so a missing or lying header cannot bypass it.
    Raises :class:`UnsafeURLError` for a blocked/oversized/too-redirected URL and lets
    ``httpx.HTTPStatusError`` propagate for non-2xx.

    If *hops* is a list, every redirect target followed is appended to it, so a caller can tell
    that a plain URL ended up at a signed one (#424). The return value is unchanged.
    """
    limit = get_settings().max_download_bytes if max_bytes is None else max_bytes
    assert_safe_url(url)

    def write(resp: httpx.Response, current: str) -> int:
        resp.raise_for_status()
        written = 0
        for chunk in _capped_chunks(resp, limit, current):
            written += len(chunk)
            fileobj.write(chunk)
        return written

    return _follow_redirects(
        url, write, headers=headers, timeout=timeout, max_redirects=max_redirects, hops=hops
    )
