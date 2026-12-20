"""Ingest own design docs (CLAUDE.md / ADR / docs/) into Qdrant design collection."""

from pathlib import Path

from doc_ingest.core.distiller import distill_design_doc
from doc_ingest.core.ingest_pipeline import IngestResult, changed_matching, ingest_changed_or_file
from doc_ingest.core.schema import Collection

COLLECTION = Collection.DESIGN.value
DESIGN_PATTERNS = ("CLAUDE.md", "AGENTS.md", "docs/*.md", "adr/*.md", "ADR/*.md")


# Path.match は右端一致でネストも拾う(意図した仕様)。vendor 済み依存の配下は除く (#394)
EXCLUDED_DIRS = frozenset(
    {"node_modules", "vendor", "third_party", ".venv", "venv", "site-packages", ".git"}
)


def _matches_design_name(p: Path) -> bool:
    return p.suffix == ".md" and any(p.match(pat) for pat in DESIGN_PATTERNS)


def _is_design_doc(p: Path) -> bool:
    if EXCLUDED_DIRS.intersection(p.parts[:-1]):
        return False
    return _matches_design_name(p)


def _changed_files() -> list[Path]:
    # 除外は「今もあるファイル」にだけ掛ける。#394 前に取り込んだ除外配下の doc が削除・改名
    # されたら、名前が設計 doc に合う限り通して point を消す (#428)
    return changed_matching(_is_design_doc, is_removable=_matches_design_name)


def ingest_design_docs(file: str | None = None) -> IngestResult:
    return ingest_changed_or_file(
        file,
        is_target=_is_design_doc,
        changed=_changed_files,
        collection=COLLECTION,
        source_label="design-doc",
        distill_fn=distill_design_doc,
        nothing_msg="no design docs changed",
    )
