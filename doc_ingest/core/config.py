"""Central configuration: one frozen Settings object loaded from the environment (#261).

.env is loaded once, inside load_settings(), instead of as an import side effect.
Modules call get_settings() when they need a value; tests swap the cached object
(see tests/conftest.py override_settings) instead of patching module constants.
"""

import logging
import math
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import load_dotenv

_log = logging.getLogger(__name__)
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"  # DOC_INGEST_DIR/.env


@dataclass(frozen=True)
class Settings:
    # embedding (doc_ingest/core/embedding.py)
    embed_url: str = "http://localhost:9092/embed/batch"
    # Secondary endpoint used when embed_url is unreachable or returns 501. Empty = none.
    embed_fallback_url: str = ""
    embed_api_key: str | None = field(default=None, repr=False)  # None -> no X-API-Key header sent
    embed_collection: str = "sessions"  # embedding-svc のモデルルーティング用
    embed_timeout: float = 180.0  # CPU e5 のコールドロードを許容
    embed_batch: int = 16  # 1 POST あたりの最大テキスト数
    # vector DB (doc_ingest/core/qdrant.py)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = field(
        default=None, repr=False
    )  # None -> unauthenticated (dev/localhost)
    # distiller (doc_ingest/core/distiller.py)
    local_llm_url: str = "http://localhost:8080"
    local_llm_model: str = ""  # llama-server は未指定で可
    local_llm_timeout: float = 120.0
    local_llm_max_tokens: int = 1500
    anthropic_api_key: str = field(default="", repr=False)
    anthropic_model: str = "claude-haiku-4-5-20251001"
    # ingest pipeline (doc_ingest/core/ingest_pipeline.py)
    # llama-server は 1 台で複数スロットが n_ctx を共有し、長い入力の並列は全滅する。既定は直列。
    distill_workers: int = 1
    # external sync (doc_ingest/ingest/external.py)
    sync_workers: int = 4
    # The URL itself is a credential. Empty -> no Discord notification.
    discord_webhook_url: str = field(default="", repr=False)
    # size limits (doc_ingest/core/chunker.py, doc_ingest/core/ingest_pipeline.py, doc_ingest/core/url_guard.py)
    # 1 文書から作るチャンク数の上限。巨大・悪意ある入力で LLM 要約と埋め込みが際限なく走るのを防ぐ (#224)。
    max_chunks_per_doc: int = 1000
    # ローカルの markdown 1 ファイルの上限 (バイト)。これを超えるファイルは読まずに見送る (#224)。
    max_local_bytes: int = 10 * 1024 * 1024
    # safe_download の既定の上限 (展開後のバイト数)。巨大な応答でディスク/メモリを埋めさせない。
    max_download_bytes: int = 50 * 1024 * 1024
    # local file ingestion root (doc_ingest/core/path_guard.py). Empty -> cwd at call time.
    doc_ingest_base_dir: str = ""

    def __post_init__(self) -> None:
        # EMBED_BATCH: range(0, n, 0) raises an opaque ValueError and a negative step silently
        # yields no batches (upsert() would then drop payloads) — fail loudly (#135).
        # *_WORKERS: ThreadPoolExecutor(max_workers<=0) raises ValueError; surface it at load time.
        # MAX_*: 0 以下だと全チャンク/全ファイル/全ダウンロードを拒否してしまう。
        for env_name, value in (
            ("EMBED_BATCH", self.embed_batch),
            ("DISTILL_WORKERS", self.distill_workers),
            ("SYNC_WORKERS", self.sync_workers),
            ("MAX_CHUNKS_PER_DOC", self.max_chunks_per_doc),
            ("MAX_LOCAL_BYTES", self.max_local_bytes),
            ("MAX_DOWNLOAD_BYTES", self.max_download_bytes),
            ("LOCAL_LLM_MAX_TOKENS", self.local_llm_max_tokens),
        ):
            if value < 1:
                raise ValueError(f"{env_name} must be >= 1, got {value}")
        # *_TIMEOUT: 0 は即失敗、nan は比較が常に偽、inf は永久待ちになる (#521)。
        for env_name, timeout in (
            ("EMBED_TIMEOUT", self.embed_timeout),
            ("LOCAL_LLM_TIMEOUT", self.local_llm_timeout),
        ):
            if not (math.isfinite(timeout) and timeout > 0):
                raise ValueError(f"{env_name} must be a positive number, got {timeout}")


def _number(env: Mapping[str, str], name: str, kind: type[int] | type[float]) -> int | float:
    raw = env[name]
    try:
        return kind(raw)
    except ValueError:
        what = "an integer" if kind is int else "a number"
        raise ValueError(f"{name} must be {what}, got {raw!r}") from None


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from `env`. With env=None, load .env once and read os.environ.

    Each field is read from the variable named after it in upper case (embed_url -> EMBED_URL)
    and parsed by its annotation; an unset variable keeps the default declared on Settings.
    """
    if env is None:
        # 明示パス: cwd(post-commit フックではコミット先リポ)に関わらずこの checkout の .env を読む。
        load_dotenv(dotenv_path=_ENV_FILE)
        env = os.environ
    if "EMBED_BACKEND" in env:
        _log.warning(
            "EMBED_BACKEND is set but ignored: the onnx_gpu backend was removed (#310); "
            "only the HTTP embedding service (EMBED_URL) is supported."
        )

    values: dict[str, object] = {}
    for f in fields(Settings):
        name = f.name.upper()
        if name not in env:
            continue
        if f.type is int or f.type is float:
            values[f.name] = _number(env, name, f.type)
        elif f.type == (str | None):
            values[f.name] = env[name] or None  # empty -> None (e.g. no API key)
        else:
            values[f.name] = env[name]
    return Settings(**values)


_settings: Settings | None = None
_lock = threading.Lock()


def get_settings() -> Settings:
    """Return the process-wide Settings, loading it on first use."""
    global _settings
    if _settings is None:
        with _lock:
            if _settings is None:
                _settings = load_settings()
    return _settings
