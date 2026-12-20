"""Thin Qdrant client wrapper. Vectors come from doc_ingest.core.embedding.embed()."""

import logging
import threading
from collections.abc import Iterable
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

from doc_ingest.core.config import get_settings
from doc_ingest.core.embedding import VECTOR_SIZE, embed

_log = logging.getLogger(__name__)


_client: QdrantClient | None = None
_client_lock = threading.Lock()

# Process-level cache of known collection names.
# Populated lazily on first ensure_collection / existence check call.
# Guards against N+1 get_collections() round-trips when syncing N sources.
_known_collections: set[str] = set()
_known_collections_lock = threading.Lock()
# ensure_collection が ingested_at の index まで確認済みの名前 (_known_collections とは別, #508)
_indexed_collections: set[str] = set()


def client() -> QdrantClient:
    global _client
    if _client is None:  # fast path (no lock)
        with _client_lock:
            if _client is None:  # double-checked locking
                cfg = get_settings()
                _client = QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key)
    return _client


def _collection_exists(name: str) -> bool:
    """Return True if *name* exists in Qdrant, using the process-level cache."""
    with _known_collections_lock:
        if name in _known_collections:
            return True
    # Cache miss — fetch from Qdrant and warm the cache for all collections.
    fetched = {col.name for col in client().get_collections().collections}
    with _known_collections_lock:
        _known_collections.update(fetched)
        return name in _known_collections


def ensure_collection(name: str) -> None:
    with _known_collections_lock:
        done = name in _indexed_collections
    if done:
        return
    # _collection_exists は ids_by_payload 等でも先に呼ばれ、名前だけをキャッシュに入れる。
    # そのため「存在する」と「index 確認済み」は別に持つ (#508)
    existed = _collection_exists(name)
    c = client()
    if existed:
        # 作成直後に index 作成だけ失敗した collection を救う。create_payload_index は冪等。
        # 他ツールの collection でも失敗しうるので、ここでの失敗は警告に留める (#493)。
        # 失敗時は確認済みにせず、次の呼び出しでまた試す
        try:
            c.create_payload_index(name, "ingested_at", field_schema=PayloadSchemaType.DATETIME)
        except Exception as e:  # noqa: BLE001
            _log.warning("ensure_collection: ingested_at index on %s: %s", name, type(e).__name__)
        else:
            with _known_collections_lock:
                _indexed_collections.add(name)
        return
    try:
        c.create_collection(
            name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    except UnexpectedResponse as e:
        # 409 = another process (a concurrent hook/cron run against the same
        # Qdrant) created *name* between our existence check and this call —
        # treat that as success rather than crashing the whole ingest (#150).
        if e.status_code == 409:
            _log.info("ensure_collection: %s already created by another process", name)
        else:
            raise
    # collection 作成と別に試す。ここで失敗すると index 確認済みにならず、次の呼び出しで
    # 「既存」扱いの分岐 (上) が index を作り直す
    c.create_payload_index(name, "ingested_at", field_schema=PayloadSchemaType.DATETIME)
    with _known_collections_lock:
        _known_collections.add(name)
        _indexed_collections.add(name)


def upsert(collection: str, points: list[dict[str, Any]]) -> None:
    if not points:
        # 全チャンクの要約に失敗した場合など。空リストを Qdrant に送らない (受理されるかは実機未確認)
        return
    ensure_collection(collection)
    vectors = embed([p["text"] for p in points])
    structs = [
        PointStruct(
            id=p["id"],
            vector=vec,
            payload={k: v for k, v in p.items() if k != "id"},
        )
        for p, vec in zip(points, vectors, strict=True)  # 件数不一致で後ろを黙って落とさない
    ]
    client().upsert(collection_name=collection, points=structs)


def search(collection: str, query: str, limit: int = 5) -> list[dict]:
    ensure_collection(collection)
    vector = embed([query], mode="search")[0]
    hits = client().query_points(collection_name=collection, query=vector, limit=limit).points
    return [
        {
            "score": round(hit.score, 4),
            "id": hit.id,
            **(hit.payload or {}),
        }
        for hit in hits
    ]


def ids_by_payload(collection: str, key: str, value: str) -> list[int]:
    """Return all point IDs where payload[key] == value (scrolls to exhaustion)."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    filt = Filter(must=[FieldCondition(key=key, match=MatchValue(value=value))])
    return _scroll_ids(collection, filt)


def ids_by_doc(collection: str, repo_id: str, rel_path: str, file_path: str) -> list[int]:
    """Ids of one document: (repo_id, rel_path) match, or the legacy points (#410).

    Legacy = same file_path and no repo_id yet, so ingesting before the migration script has run
    replaces the old points instead of duplicating them.
    """
    from qdrant_client.models import (
        FieldCondition,
        Filter,
        IsEmptyCondition,
        MatchValue,
        PayloadField,
    )

    filt = Filter(
        should=[
            Filter(
                must=[
                    FieldCondition(key="repo_id", match=MatchValue(value=repo_id)),
                    FieldCondition(key="rel_path", match=MatchValue(value=rel_path)),
                ]
            ),
            Filter(
                must=[
                    FieldCondition(key="file_path", match=MatchValue(value=file_path)),
                    IsEmptyCondition(is_empty=PayloadField(key="repo_id")),
                ]
            ),
        ]
    )
    return _scroll_ids(collection, filt)


def _scroll_ids(collection: str, filt) -> list[int]:
    if not _collection_exists(collection):
        return []
    ids: list[int] = []
    offset = None
    while True:
        records, offset = client().scroll(
            collection_name=collection,
            scroll_filter=filt,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        ids.extend(r.id for r in records)
        if offset is None:
            break
    return ids


def payload_values(collection: str, key: str, must: dict[str, str] | None = None) -> set[str]:
    """Distinct string values of payload[key] over the collection (scrolls to exhaustion).

    *must* = {payload key: value} narrows the points to those matching all pairs (#508).
    """
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    if not _collection_exists(collection):
        return set()
    filt = (
        Filter(must=[FieldCondition(key=k, match=MatchValue(value=v)) for k, v in must.items()])
        if must
        else None
    )
    values: set[str] = set()
    offset = None
    while True:
        records, offset = client().scroll(
            collection_name=collection,
            scroll_filter=filt,
            limit=256,
            offset=offset,
            with_payload=[key],
            with_vectors=False,
        )
        for r in records:
            v = (r.payload or {}).get(key)
            if isinstance(v, str):
                values.add(v)
        if offset is None:
            break
    return values


def delete_by_ids(collection: str, ids: list[int]) -> None:
    """Delete points by explicit ID list."""
    if not ids:
        return
    if not _collection_exists(collection):
        return
    client().delete(collection_name=collection, points_selector=ids)


def replace_points(
    collection: str,
    key: str,
    value: str,
    points: list[dict[str, Any]],
    keep_extra_ids: Iterable[int] = (),
    repo_scope: tuple[str, str] | None = None,
) -> None:
    """Replace the points of one document (payload[key] == value) with *points*.

    The order is the invariant (#57/#60/#85/#215): fetch the old ids, upsert, and only then delete
    the old ids that are not in the new set, so a failed distill/embed/upsert leaves the old data.
    *keep_extra_ids* are ids to keep although they are not in *points* (chunks whose distillation
    failed this time: keep their previous point instead of losing it).
    *repo_scope* = (repo_id, rel_path) additionally matches the points of the same document under
    another directory name, plus legacy points without repo_id whose payload[key] == value (#410).
    """
    if repo_scope is None:
        old_ids = ids_by_payload(collection, key, value)
    else:
        old_ids = ids_by_doc(collection, repo_scope[0], repo_scope[1], value)
    if points:
        upsert(collection, points)
    keep = {p["id"] for p in points} | set(keep_extra_ids)
    stale = [i for i in old_ids if i not in keep]
    if stale:
        delete_by_ids(collection, stale)


def list_collections() -> list[dict]:
    from qdrant_client.models import OrderBy

    cols = client().get_collections().collections
    result = []
    for col in sorted(cols, key=lambda c: c.name):
        info = client().get_collection(col.name)
        # Use order_by with limit=1 to fetch only the single most-recent record.
        # scroll(limit=50) over SHA-256-keyed points gave no ordering guarantee,
        # so max(ingested_at) over the first 50 results was incorrect (#91).
        try:
            records, _ = client().scroll(
                collection_name=col.name,
                limit=1,
                order_by=OrderBy(key="ingested_at", direction="desc"),
                with_payload=["ingested_at"],
            )
            last = (
                records[0].payload.get("ingested_at", "") if records and records[0].payload else ""
            )
            last_ingested = last[:19].replace("T", " ") if last else "—"
        except Exception as e:  # noqa: BLE001 — 共有 Qdrant の他ツールのコレクションには ingested_at の index が無い
            # order_by は index の無い payload では失敗しうる。1 件の失敗で一覧全体を落とさない
            _log.warning("list: cannot read last ingested of %s (%s)", col.name, type(e).__name__)
            last_ingested = "?"
        result.append(
            {"name": col.name, "points": info.points_count, "last_ingested": last_ingested}
        )
    return result
