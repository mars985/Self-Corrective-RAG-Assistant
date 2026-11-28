"""Document ingestion: load -> chunk -> embed -> store."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.config import Settings, get_settings
from app.rag.chunking import chunk_markdown
from app.rag.store import VectorStore, get_store

logger = logging.getLogger(__name__)

SUPPORTED = {".md", ".markdown", ".txt", ".html", ".htm", ".rst"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class IngestError(Exception):
    """Something the user can fix: bad file type, empty file, dead URL."""


@dataclass
class RawDocument:
    source_file: str
    title: str
    text: str
    doc_url: str = ""
    category: str = ""


@dataclass
class Report:
    documents: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)

    @property
    def chunks_added(self) -> int:
        return sum(d["chunks"] for d in self.documents)

    def as_dict(self) -> dict:
        return {
            "documents_ingested": len(self.documents),
            "chunks_added": self.chunks_added,
            "documents": self.documents,
            "skipped": self.skipped,
        }


def html_to_markdown(html: str) -> str:
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    return markdownify(str(main), heading_style="ATX")


def load_text(name: str, raw: bytes | str, doc_url: str = "") -> RawDocument:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    suffix = Path(name).suffix.lower()

    if suffix and suffix not in SUPPORTED:
        raise IngestError(
            f"unsupported file type '{suffix}'; expected one of {', '.join(sorted(SUPPORTED))}"
        )
    if suffix in {".html", ".htm"} or text.lstrip()[:200].lower().startswith(("<!doctype html", "<html")):
        text = html_to_markdown(text)
    if not text.strip():
        raise IngestError(f"'{name}' is empty after parsing")

    heading = re.search(r"^#\s+(.+)$", text, re.M)
    title = heading.group(1).strip() if heading else Path(name).stem.replace("_", " ").title()
    return RawDocument(source_file=name, title=title, text=text, doc_url=doc_url)


def load_url(url: str) -> RawDocument:
    if not url.startswith(("http://", "https://")):
        raise IngestError(f"'{url}' is not an http(s) URL")
    try:
        response = httpx.get(url, timeout=30, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise IngestError(f"could not fetch {url}: {exc}") from exc

    name = Path(httpx.URL(url).path).name or "remote"
    if "html" in response.headers.get("content-type", "") and not name.endswith((".md", ".txt")):
        name = f"{Path(name).stem or 'page'}.html"
    return load_text(name, response.text, doc_url=url)


def load_corpus_dir(corpus_dir: Path) -> list[RawDocument]:
    """Load the bundled corpus, using manifest.json for titles and canonical URLs."""
    from scripts.fetch_corpus import load_manifest

    manifest = load_manifest()
    documents = []
    for path in sorted(corpus_dir.glob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        entry = manifest.get(path.name, {})
        doc = load_text(path.name, path.read_text(encoding="utf-8"))
        documents.append(
            RawDocument(
                source_file=path.name,
                title=entry.get("title") or doc.title,
                text=doc.text,
                doc_url=entry.get("doc_url", ""),
                category=entry.get("category", ""),
            )
        )
    return documents


def ingest_documents(
    documents: list[RawDocument],
    store: VectorStore | None = None,
    settings: Settings | None = None,
) -> Report:
    """Chunk and index documents, replacing existing chunks for the same source."""
    settings = settings or get_settings()
    store = store or get_store()
    report = Report()

    for doc in documents:
        chunks = chunk_markdown(
            doc.text,
            doc_title=doc.title,
            source_file=doc.source_file,
            doc_url=doc.doc_url,
            category=doc.category,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not chunks:
            report.skipped.append({"source": doc.source_file, "reason": "no chunks produced"})
            continue

        replaced = store.delete_source(doc.source_file)
        store.add(chunks)

        report.documents.append(
            {
                "source_file": doc.source_file,
                "title": doc.title,
                "url": doc.doc_url,
                "chunks": len(chunks),
                "chunks_with_code": sum(1 for c in chunks if c.metadata["has_code"]),
                "avg_chunk_chars": sum(c.metadata["char_count"] for c in chunks) // len(chunks),
                "replaced_chunks": replaced,
            }
        )
        logger.info("ingested %s -> %d chunks", doc.source_file, len(chunks))

    return report


def ingest_corpus(
    store: VectorStore | None = None,
    settings: Settings | None = None,
    reset: bool = False,
) -> Report:
    settings = settings or get_settings()
    store = store or get_store()
    if reset:
        store.reset()

    if not settings.corpus_dir.exists():
        raise IngestError(
            f"corpus directory {settings.corpus_dir} not found -- "
            "run `python -m scripts.fetch_corpus` first"
        )
    documents = load_corpus_dir(settings.corpus_dir)
    if not documents:
        raise IngestError(f"no supported documents in {settings.corpus_dir}")
    return ingest_documents(documents, store, settings)
