"""Fake LLM and vector store, so the whole graph runs without an API key."""

from dataclasses import dataclass, field

from langchain_core.documents import Document
from pydantic import BaseModel

from app.rag.prompts import Analysis, Grounding, Relevance, Rewrite
from app.rag.store import DocumentInfo


@dataclass
class StubLLM:
    """Scripted stand-in for LLMClient.

    `grade_rounds` is consumed one entry per grading call: [["irrelevant"], ["relevant"]]
    fails the first retrieval and succeeds after one rewrite.
    """

    answer: str = "Use `field_validator` with `mode='before'` [1]."
    query_type: str = "how_to"
    rewritten_query: str = "rewritten query"
    grade_rounds: list[list[str]] = field(default_factory=list)
    default_grade: str = "relevant"
    grounded_sequence: list[bool] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=lambda: ["a made-up claim"])
    fail_on: set[str] = field(default_factory=set)

    calls: list[str] = field(default_factory=list, init=False)
    prompts: list[str] = field(default_factory=list, init=False)
    _grade_round: int = field(default=0, init=False)
    _grounding_round: int = field(default=0, init=False)

    available: bool = True

    async def structured(self, messages, schema: type[BaseModel], fallback=None):
        name = schema.__name__
        self.calls.append(name)
        self.prompts.append(str(messages[-1][1]))

        if name in self.fail_on:
            if fallback is None:
                raise RuntimeError(f"stub failure for {name}")
            return fallback, f"{name} failed (stubbed)"

        if schema is Analysis:
            question = self.prompts[-1].split("Current question: ")[-1].strip()
            return Analysis(search_query=question, query_type=self.query_type), ""

        if schema is Rewrite:
            return Rewrite(query=f"{self.rewritten_query} {self._grade_round}"), ""

        if schema is Relevance:
            return Relevance(grade=self._grades(1)[0], reason="stub"), ""

        if schema is Grounding:
            grounded = self._next_grounding()
            return (
                Grounding(
                    grounded=grounded,
                    unsupported_claims=[] if grounded else list(self.unsupported_claims),
                    reason="stub",
                ),
                "",
            )

        raise AssertionError(f"stub has no script for {name}")

    async def structured_many(self, batches, schema: type[BaseModel], fallback):
        self.calls.append(schema.__name__)
        for batch in batches:
            self.prompts.append(str(batch[-1][1]))

        if schema.__name__ in self.fail_on:
            return [(fallback, "grading failed (stubbed)") for _ in batches]

        grades = self._grades(len(batches))
        self._grade_round += 1
        return [(Relevance(grade=g, reason="stub"), "") for g in grades]

    async def text(self, messages):
        self.calls.append("generate")
        self.prompts.append(str(messages[-1][1]))
        if "generate" in self.fail_on:
            raise RuntimeError("stub generation failure")
        return self.answer

    def _grades(self, count: int) -> list[str]:
        if self._grade_round < len(self.grade_rounds):
            scripted = self.grade_rounds[self._grade_round]
            last = scripted[-1] if scripted else self.default_grade
            return [scripted[i] if i < len(scripted) else last for i in range(count)]
        return [self.default_grade] * count

    def _next_grounding(self) -> bool:
        if self._grounding_round < len(self.grounded_sequence):
            value = self.grounded_sequence[self._grounding_round]
        else:
            value = True
        self._grounding_round += 1
        return value


@dataclass
class StubVectorStore:
    """In-memory stand-in for VectorStore, with no embedding calls."""

    documents: list[Document] = field(default_factory=list)
    score: float = 0.9
    calls: list[str] = field(default_factory=list, init=False)

    def search(self, query: str, k: int | None = None):
        self.calls.append(query)
        return [(d, self.score) for d in self.documents[: k or 5]]

    def is_empty(self) -> bool:
        return not self.documents

    def count(self) -> int:
        return len(self.documents)

    def add(self, documents: list[Document]) -> int:
        self.documents.extend(documents)
        return len(documents)

    def delete_source(self, source_file: str) -> int:
        before = len(self.documents)
        self.documents = [
            d for d in self.documents if d.metadata.get("source_file") != source_file
        ]
        return before - len(self.documents)

    def reset(self):
        self.documents = []

    def list_documents(self) -> list[DocumentInfo]:
        by_source: dict[str, DocumentInfo] = {}
        for doc in self.documents:
            meta = doc.metadata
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
        return list(by_source.values())


def make_document(
    text: str = "Field validators run before or after parsing.",
    chunk_id: str = "c1",
    source_file: str = "pydantic_validators.md",
    title: str = "Pydantic v2 - Validators",
    section: str = "Field validators",
) -> Document:
    return Document(
        page_content=f"{title} > {section}\n\n{text}",
        metadata={
            "chunk_id": chunk_id,
            "source_file": source_file,
            "doc_title": title,
            "doc_url": "https://docs.pydantic.dev/latest/concepts/validators/",
            "category": "how-to",
            "section": section,
            "breadcrumb": f"{title} > {section}",
            "has_code": False,
            "char_count": len(text),
        },
    )
