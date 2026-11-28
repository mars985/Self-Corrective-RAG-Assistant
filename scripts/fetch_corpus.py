"""Fetch the Pydantic v2 docs corpus into data/corpus/ (already committed).

    python -m scripts.fetch_corpus
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

RAW_BASE = "https://raw.githubusercontent.com/pydantic/pydantic/main/"
DOCS_BASE = "https://docs.pydantic.dev/latest/"


@dataclass(frozen=True)
class Source:
    """One corpus document: where to fetch it and the page to cite."""

    filename: str
    title: str
    repo_path: str
    doc_url: str
    category: str


SOURCES: list[Source] = [
    Source(
        filename="pydantic_models.md",
        title="Pydantic v2 - Models",
        repo_path="docs/concepts/models.md",
        doc_url=f"{DOCS_BASE}concepts/models/",
        category="conceptual",
    ),
    Source(
        filename="pydantic_validators.md",
        title="Pydantic v2 - Validators",
        repo_path="docs/concepts/validators.md",
        doc_url=f"{DOCS_BASE}concepts/validators/",
        category="how-to",
    ),
    Source(
        filename="pydantic_fields.md",
        title="Pydantic v2 - Fields",
        repo_path="docs/concepts/fields.md",
        doc_url=f"{DOCS_BASE}concepts/fields/",
        category="api-reference",
    ),
    Source(
        filename="pydantic_serialization.md",
        title="Pydantic v2 - Serialization",
        repo_path="docs/concepts/serialization.md",
        doc_url=f"{DOCS_BASE}concepts/serialization/",
        category="how-to",
    ),
    Source(
        filename="pydantic_migration.md",
        title="Pydantic v1 to v2 - Migration Guide",
        repo_path="docs/migration.md",
        doc_url=f"{DOCS_BASE}migration/",
        category="troubleshooting",
    ),
]


def fetch_all(timeout: float = 30.0) -> Path:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []

    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for src in SOURCES:
            url = RAW_BASE + src.repo_path
            print(f"  fetching {src.filename} <- {src.repo_path}", flush=True)
            resp = client.get(url)
            resp.raise_for_status()

            dest = CORPUS_DIR / src.filename
            dest.write_text(resp.text, encoding="utf-8")

            entry = asdict(src) | {"bytes": len(resp.text), "fetched_from": url}
            manifest.append(entry)

    manifest_path = CORPUS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def load_manifest() -> dict[str, dict]:
    """Filename -> source metadata, used by the ingester for citation URLs."""
    manifest_path = CORPUS_DIR / "manifest.json"
    if not manifest_path.exists():
        return {}
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {e["filename"]: e for e in entries}


if __name__ == "__main__":
    try:
        path = fetch_all()
    except httpx.HTTPError as exc:
        print(f"fetch failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    total = sum(f.stat().st_size for f in CORPUS_DIR.glob("*.md"))
    print(f"\n{len(SOURCES)} documents -> {CORPUS_DIR} ({total / 1024:.0f} KB)")
    print(f"manifest: {path}")
