#!/usr/bin/env python3
"""Add `repo_id` (root commit SHA, 12 hex) to existing points and move them to the new ids (#410).

New id = make_id(f"{repo_id}:{rel_path}:{chunk_index}"), rel_path = file_path without the leading
"<repo>/" (also written to the payload). chunk_index is not stored, so it is recovered by finding
the i for which make_id(f"{file_path}:{i}") equals the old id.

  .venv/bin/python scripts/migrate_repo_id.py PATH [PATH ...]            # dry-run (default)
  .venv/bin/python scripts/migrate_repo_id.py PATH [PATH ...] --apply    # write
  .venv/bin/python scripts/migrate_repo_id.py PATH ... design --apply    # one collection

PATH = local checkouts. Directory name -> root SHA is built from them. A name that maps to two
or more root SHAs is only reported. Points whose repo is unknown, or whose chunk_index is not
found within MAX_CHUNK_INDEX, are reported and left untouched. Per batch: upsert (with the
vector) first, then delete the old ids. Re-running is a no-op (points with repo_id are skipped).
Run on the machine that owns the Qdrant credentials. Production runs are a human decision.

Order for a production --apply (an old-code ingest running in between silently undoes the move:
the old replace_points matches on file_path only, so migrated points are deleted as stale and
re-created under the old ids, and chunks whose distillation failed are lost):
  1. Stop the git hooks and cron that run ingest.
  2. Dry-run; check the printed Qdrant host (query/userinfo are never printed) and the counts.
  3. Deploy PR2 (ingest on the new ids) and --apply in either order: PR2's replace_points also
     matches legacy points (same file_path, no repo_id), so neither order duplicates points.
  4. Re-run the dry-run: 対象 is 0, or only report-only/skipped points remain (they stay counted).
     Then re-enable hooks and cron.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client.models import PointStruct

from doc_ingest.core.config import get_settings
from doc_ingest.core.doc_key import _repo_info, repo_root_id
from doc_ingest.core.ids import make_id
from doc_ingest.core.schema import Collection
from doc_ingest.core.url_guard import strip_url

COLLECTIONS = (Collection.DESIGN.value, Collection.NOTES.value)
MAX_CHUNK_INDEX = 1000
BATCH = 100


def build_name_map(paths) -> tuple[dict[str, str], dict[str, set[str]]]:
    """(name -> root id for unambiguous names, name -> ids for ambiguous names)."""
    found: dict[str, set[str]] = defaultdict(set)
    for p in paths:
        info = _repo_info(Path(p).resolve())
        rid = repo_root_id(p)
        if info is not None and rid:
            found[info[1]].add(rid)
    ok = {n: next(iter(s)) for n, s in found.items() if len(s) == 1}
    return ok, {n: s for n, s in found.items() if len(s) > 1}


def find_chunk_index(file_path: str, old_id: str) -> int | None:
    for i in range(MAX_CHUNK_INDEX):
        if make_id(f"{file_path}:{i}") == old_id:
            return i
    return None


def _scroll_all(client, name):
    out, offset = [], None
    while True:
        recs, offset = client.scroll(
            collection_name=name, limit=256, offset=offset, with_payload=True, with_vectors=True
        )
        out.extend(recs)
        if offset is None:
            return out


def _existing_ids(client, name, ids) -> set[str]:
    found: set[str] = set()
    for s in range(0, len(ids), BATCH):
        recs = client.retrieve(
            collection_name=name, ids=ids[s : s + BATCH], with_payload=False, with_vectors=False
        )
        found.update(str(r.id) for r in recs)
    return found


def migrate_collection(client, name, names, ambiguous, apply, out=print) -> dict[str, int]:
    stats = {"target": 0, "migrated": 0, "old_only": 0, "report_only": 0, "skipped": 0}
    if not client.collection_exists(name):
        out(f"[{name}] コレクション無し (0 件)")
        return stats
    plan = []  # (old_id, new PointStruct)
    todo = []
    for p in _scroll_all(client, name):
        payload = dict(p.payload or {})
        if not payload.get("repo_id"):
            todo.append(p)
    out(f"[{name}] 対象 {len(todo)} 件 (repo_id 無し)")
    for p in todo:
        payload = dict(p.payload or {})
        stats["target"] += 1
        repo, fp = payload.get("repo", ""), payload.get("file_path", "")
        if repo in ambiguous:
            out(f"    [報告のみ] 名前 {repo!r} に root SHA が複数: {sorted(ambiguous[repo])}")
            stats["report_only"] += 1
        elif repo not in names or not fp:
            stats["skipped"] += 1
        elif (i := find_chunk_index(fp, str(p.id))) is None:
            out(f"    [報告のみ] chunk_index が見つからない: {fp} ({p.id})")
            stats["report_only"] += 1
        else:
            # fp = "<repo>/<rel>"。id はディレクトリ名を含まない rel で作る (doc_ingest.core.ingest_pipeline と同じ)
            rel = fp[len(repo) + 1 :] if fp.startswith(f"{repo}/") else fp
            payload["repo_id"] = names[repo]
            payload["rel_path"] = rel
            new_id = make_id(f"{names[repo]}:{rel}:{i}")
            plan.append((p.id, PointStruct(id=new_id, vector=p.vector, payload=payload)))
    # 新 id が既にある (PR2 の ingest が先に走った / 前回が upsert 後に止まった) なら上書きしない
    present = _existing_ids(client, name, [n.id for _, n in plan])
    stats["old_only"] = sum(1 for _, n in plan if n.id in present)
    stats["migrated"] = len(plan) - stats["old_only"]
    if apply:
        for s in range(0, len(plan), BATCH):
            chunk = plan[s : s + BATCH]
            fresh = [n for _, n in chunk if n.id not in present]
            if fresh:
                client.upsert(collection_name=name, points=fresh)
            client.delete(collection_name=name, points_selector=[o for o, _ in chunk])
    out(
        f"[{name}] 対象 {stats['target']} / 移行{'' if apply else '予定'} {stats['migrated']}"
        f" / 新 id 既存のため旧のみ削除{'' if apply else '予定'} {stats['old_only']}"
        f" / 報告のみ {stats['report_only']} / スキップ {stats['skipped']}"
    )
    return stats


def migrate(client, collections, paths, apply: bool, out=print) -> dict[str, dict[str, int]]:
    names, ambiguous = build_name_map(paths)
    for n, ids in sorted(ambiguous.items()):
        out(f"名前 {n!r} は root SHA が {len(ids)} 種類あるため触りません")
    res = {c: migrate_collection(client, c, names, ambiguous, apply, out) for c in collections}
    if not apply:
        out("dry-run です。書き込むには --apply を付けてください。")
    return res


def main(argv=None, client=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("items", nargs="+", help="リポのパス (複数可) と、任意でコレクション名")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    cols = [i for i in args.items if i in COLLECTIONS]
    paths = [i for i in args.items if i not in COLLECTIONS]
    if not paths:
        ap.error("リポのパスを 1 つ以上指定してください")
    if client is None:
        from doc_ingest.core.qdrant import client as get_client

        client = get_client()
    out_url = strip_url(get_settings().qdrant_url)
    print(f"接続先: {out_url} ({'--apply: 書き込みます' if args.apply else 'dry-run'})")
    migrate(client, cols or COLLECTIONS, paths, args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
