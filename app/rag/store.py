"""ChromaDB vector store."""

import logging
import time
from collections import deque
from dataclasses import dataclass, field

from langchain_core.documents import Document

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class DocumentInfo:
    """Summary of one ingested document, for GET /documents."""

    source_file: str
    title: str = ""
    url: str = ""
    category: str = ""
    chunk_count: int = 0
    total_chars: int = 0
    sections: set = field(default_factory=set)

    def as_dict(self) -> dict:
        return {
            "source_file": self.source_file,
            "title": self.title,
            "url": self.url,
            "category": self.category,
            "chunk_count": self.chunk_count,
            "section_count": len(self.sections),
            "total_chars": self.total_chars,
        }


class VectorStore:
    """Wraps Chroma. Everything is lazy so importing this doesn't hit the network."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._store = None
        self._sent: deque[tuple[float, int]] = deque()  # (time, texts) for the rate limit

    @property
    def store(self):
        if self._store is None:
            from langchain_chroma import Chroma
            from langchain_openai import OpenAIEmbeddings

            custom_provider = bool(self.settings.openai_base_url)
            embeddings = OpenAIEmbeddings(
                model=self.settings.embedding_model,
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url or None,
                max_retries=self.settings.api_max_retries,
                chunk_size=self.settings.embedding_batch_size,
                # The length check sends token IDs, which only OpenAI accepts.
                check_embedding_ctx_length=not custom_provider,
            )
            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._store = Chroma(
                collection_name=self.settings.collection_name,
                embedding_function=embeddings,
                persist_directory=str(self.settings.chroma_dir),
                # Cosine keeps relevance scores in 0-1; Chroma's default L2 makes them negative.
                collection_metadata={"hnsw:space": "cosine"},
            )
        return self._store

    # --- writes ---
    def add(self, documents: list[Document]) -> int:
        if not documents:
            return 0
        limit = self.settings.embedding_texts_per_minute
        size = max(1, self.settings.embedding_batch_size)
        if limit:
            size = min(size, limit)
        for start in range(0, len(documents), size):
            batch = documents[start : start + size]
            self._throttle(len(batch))
            self.store.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])
        return len(documents)

    def _throttle(self, n: int) -> None:
        """Wait until embedding n more texts fits the per-minute limit (rolling 60s)."""
        limit = self.settings.embedding_texts_per_minute
        if not limit:
            return
        while True:
            now = time.monotonic()
            while self._sent and now - self._sent[0][0] >= 60:
                self._sent.popleft()
            used = sum(count for _, count in self._sent)
            if used + n <= limit:
                break
            wait = 60 - (now - self._sent[0][0]) + 0.5
            logger.info("embedding rate limit: waiting %.0fs (%d/%d in the last minute)", wait, used, limit)
            time.sleep(wait)
        self._sent.append((time.monotonic(), n))

    def delete_source(self, source_file: str) -> int:
        """Remove every chunk from one document. Returns how many were removed."""
        existing = self.store.get(where={"source_file": source_file})
        ids = existing.get("ids", [])
        if ids:
            self.store.delete(ids=ids)
        return len(ids)

    def reset(self):
        try:
            self.store.delete_collection()
        except Exception as exc:
            logger.debug("delete_collection: %s", exc)
        self._store = None

    # --- reads ---
    def count(self) -> int:
        try:
            return self.store._collection.count()
        except Exception:
            return 0

    def is_empty(self) -> bool:
        return self.count() == 0

    def search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """Similarity search. Returns (document, relevance score 0-1)."""
        k = k or self.settings.top_k
        pairs = self.store.similarity_search_with_relevance_scores(query, k=k)
        return [(doc, round(float(score), 4)) for doc, score in pairs]

    def list_documents(self) -> list[DocumentInfo]:
        raw = self.store.get(include=["metadatas"])
        by_source: dict[str, DocumentInfo] = {}

        for meta in raw.get("metadatas") or []:
            key = meta.get("source_file", "unknown")
            if key not in by_source:
                by_source[key] = DocumentInfo(
                    source_file=key,
                    title=meta.get("doc_title", key),
                    url=meta.get("doc_url", ""),
                    category=meta.get("category", ""),
                )
            info = by_source[key]
            info.chunk_count += 1
            info.total_chars += int(meta.get("char_count", 0) or 0)
            info.sections.add(meta.get("section", ""))

        return sorted(by_source.values(), key=lambda d: d.source_file)


_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
