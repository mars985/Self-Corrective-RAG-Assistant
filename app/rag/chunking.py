"""Header-aware markdown chunking that never splits inside a code fence."""

import hashlib
import re
import textwrap

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

HEADER_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")


def split_by_headers(text: str) -> list[tuple[dict, str]]:
    """Split markdown on H1-H3 into (headers, body) sections, keeping lines verbatim.

    LangChain's MarkdownHeaderTextSplitter strips whitespace from every line,
    which flattens the indentation of code examples.
    """
    sections: list[tuple[dict, str]] = []
    headers: dict[str, str] = {}
    lines: list[str] = []
    fence = ""

    def flush():
        body = "\n".join(lines).strip("\n")
        if body.strip():
            sections.append((dict(headers), body))
        lines.clear()

    for line in text.split("\n"):
        stripped = line.lstrip()
        if fence:
            if stripped.startswith(fence) and not stripped[len(fence):].strip("`").strip():
                fence = ""
        elif stripped.startswith("```"):
            fence = stripped[: len(stripped) - len(stripped.lstrip("`"))]
        else:
            match = HEADER_RE.match(line)
            if match:
                flush()
                level = len(match.group(1))
                for depth in range(level, 4):
                    headers.pop(f"h{depth}", None)
                headers[f"h{level}"] = match.group(2)
                continue
        lines.append(line)
    flush()
    return sections

# Matches ```lang ... ``` and tolerates a missing closing fence at end of file.
FENCE_RE = re.compile(r"^([ \t]*)(`{3,})([^\n`]*)\n(.*?)(?:^[ \t]*\2[ \t]*$|\Z)", re.S | re.M)


def split_into_blocks(text: str) -> list[tuple[str, str]]:
    """Split a section into ("prose"|"code", text) blocks."""
    blocks = []
    pos = 0
    for match in FENCE_RE.finditer(text):
        prose = textwrap.dedent(text[pos : match.start()]).strip()
        if prose:
            blocks.append(("prose", prose))
        # Dedent as a block so nested examples keep their relative indentation.
        blocks.append(("code", textwrap.dedent(match.group(0)).strip("\n")))
        pos = match.end()
    tail = textwrap.dedent(text[pos:]).strip()
    if tail:
        blocks.append(("prose", tail))
    return blocks


def split_oversized(kind: str, text: str, chunk_size: int) -> list[str]:
    """Break up a single block too big for one chunk."""
    if len(text) <= chunk_size:
        return [text]

    if kind == "code":
        # Split on lines and re-fence each piece with its language.
        lines = text.strip("`").split("\n")
        lang = lines[0].strip() if lines and not lines[0].startswith(" ") else ""
        body = [ln for ln in lines[1:] if not ln.strip().startswith("```")]

        pieces, current = [], []
        for line in body:
            if current and sum(len(x) + 1 for x in current) + len(line) > chunk_size - 20:
                pieces.append("\n".join(current))
                current = []
            current.append(line)
        if current:
            pieces.append("\n".join(current))
        return [f"```{lang}\n{p}\n```" for p in pieces]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=0, separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_text(text)


def pack(blocks: list[tuple[str, str]], chunk_size: int, overlap: int) -> list[str]:
    """Greedily fit blocks into chunks without exceeding chunk_size."""
    chunks: list[str] = []
    current: list[str] = []
    last_kind = "prose"

    for kind, text in blocks:
        for piece in split_oversized(kind, text, chunk_size):
            current_len = sum(len(c) + 2 for c in current)
            if current and current_len + len(piece) > chunk_size:
                chunks.append("\n\n".join(current))
                # Overlap prose only; repeated code makes near-duplicate chunks.
                if overlap and last_kind == "prose":
                    current = [current[-1][-overlap:].lstrip()]
                else:
                    current = []
            current.append(piece)
            last_kind = kind

    if current:
        text = "\n\n".join(current)
        if text.strip():
            chunks.append(text)
    return chunks


def build_breadcrumb(doc_title: str, metadata: dict) -> str:
    parts = [doc_title] + [metadata[k] for k in ("h1", "h2", "h3") if metadata.get(k)]
    # Drop repeats, e.g. when a page's H1 matches its title.
    return " > ".join(p for i, p in enumerate(parts) if i == 0 or p != parts[i - 1])


def chunk_markdown(
    text: str,
    doc_title: str,
    source_file: str,
    doc_url: str = "",
    category: str = "",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Chunk one markdown document into embedding-ready Documents."""
    documents = []

    for headers, body_text in split_by_headers(text):
        breadcrumb = build_breadcrumb(doc_title, headers)
        section_path = " > ".join(headers[k] for k in ("h1", "h2", "h3") if headers.get(k))
        blocks = split_into_blocks(body_text)

        for body in pack(blocks, chunk_size, chunk_overlap):
            index = len(documents)
            content = f"{breadcrumb}\n\n{body}"
            chunk_id = hashlib.sha1(f"{source_file}:{index}:{body[:120]}".encode()).hexdigest()[:16]

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "chunk_id": chunk_id,
                        "source_file": source_file,
                        "doc_title": doc_title,
                        "doc_url": doc_url,
                        "category": category,
                        "section": section_path or "(intro)",
                        "breadcrumb": breadcrumb,
                        "has_code": "```" in body,
                        "char_count": len(content),
                    },
                )
            )
    return documents
