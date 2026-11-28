"""Tests for the chunking strategy."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.chunking import chunk_markdown

CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"

SAMPLE = """\
# Validators

Intro paragraph about validation.

## Field validators

Field validators run on individual fields.

```python
from pydantic import BaseModel, field_validator

class User(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def check(cls, v: str) -> str:
        return v.strip()
```

Text following the code block.

## Model validators

Model validators see the whole model.
"""


def chunk(text=SAMPLE, **kwargs):
    return chunk_markdown(
        text, doc_title="Pydantic v2 - Validators", source_file="validators.md", **kwargs
    )


def test_every_chunk_starts_with_its_breadcrumb():
    for doc in chunk():
        assert doc.page_content.startswith(doc.metadata["breadcrumb"])


def test_breadcrumb_reflects_the_header_hierarchy():
    breadcrumbs = {d.metadata["breadcrumb"] for d in chunk()}
    assert "Pydantic v2 - Validators > Validators > Field validators" in breadcrumbs


def test_code_fences_are_never_split():
    for doc in chunk():
        assert doc.page_content.count("```") % 2 == 0, "unbalanced fence in a chunk"


def test_code_block_stays_with_its_section():
    code_chunks = [d for d in chunk() if d.metadata["has_code"]]
    assert len(code_chunks) == 1
    assert "field_validator" in code_chunks[0].page_content
    assert code_chunks[0].metadata["section"] == "Validators > Field validators"


def test_oversized_code_block_splits_on_lines_and_stays_fenced():
    big = "# T\n\n## S\n\n```python\n" + "\n".join(
        f"line_{i} = {i}" for i in range(300)
    ) + "\n```\n"
    chunks = chunk(big, chunk_size=400)

    assert len(chunks) > 1
    for doc in chunks:
        assert doc.page_content.count("```") % 2 == 0
        assert "```python" in doc.page_content  # language survives the split
        # No fragment may end mid-assignment.
        for line in doc.page_content.splitlines():
            if line.startswith("line_"):
                assert line.count("=") == 1


def test_chunks_respect_the_size_budget():
    # Breadcrumb prefix is added after packing, so allow for its length.
    for doc in chunk(chunk_size=600):
        body = doc.page_content[len(doc.metadata["breadcrumb"]) :]
        assert len(body) <= 600 + 200


def test_metadata_is_complete_and_chroma_compatible():
    required = {
        "chunk_id", "source_file", "doc_title", "doc_url", "category",
        "section", "breadcrumb", "has_code", "char_count",
    }
    for doc in chunk(doc_url="https://example.com", category="how-to"):
        assert required <= set(doc.metadata)
        # Chroma rejects non-primitive metadata values.
        for value in doc.metadata.values():
            assert isinstance(value, (str, int, float, bool))


def test_chunk_ids_are_unique():
    ids = [d.metadata["chunk_id"] for d in chunk()]
    assert len(ids) == len(set(ids))


def test_empty_document_produces_no_chunks():
    assert chunk("") == []


@pytest.mark.skipif(not CORPUS.exists(), reason="corpus not fetched")
def test_real_corpus_chunks_sanely():
    """Guard against the strategy degenerating on real input."""
    for path in CORPUS.glob("*.md"):
        chunks = chunk_markdown(
            path.read_text(encoding="utf-8"),
            doc_title=path.stem,
            source_file=path.name,
            chunk_size=1000,
            chunk_overlap=150,
        )
        assert chunks, f"{path.name} produced no chunks"
        for doc in chunks:
            assert doc.page_content.count("```") % 2 == 0
        # A run of tiny chunks means the splitter is fragmenting the document.
        median = sorted(d.metadata["char_count"] for d in chunks)[len(chunks) // 2]
        assert median > 200, f"{path.name} chunks are suspiciously small"


def test_code_indentation_is_preserved():
    """Python examples must keep their indentation, including nested blocks."""
    from app.rag.chunking import chunk_markdown

    md = (
        "# Validators\n\n## Field validators\n\nSome prose.\n\n"
        "=== \"Decorator\"\n\n"
        "    ```python\n"
        "    class Model(BaseModel):\n"
        "        # a comment, not a header\n"
        "        @field_validator('x', mode='before')\n"
        "        def f(cls, v):\n"
        "            return v\n"
        "    ```\n"
    )
    chunks = chunk_markdown(md, doc_title="Docs", source_file="v.md")
    body = "\n".join(c.page_content for c in chunks)
    assert "class Model(BaseModel):\n    # a comment, not a header\n    @field_validator" in body
    assert "        return v" in body
    # '# a comment' inside the fence must not start a new section
    assert all("a comment" not in c.metadata["section"] for c in chunks)
    assert chunks[-1].metadata["section"] == "Validators > Field validators"
