"""Graph state."""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel

QueryType = Literal["conceptual", "how_to", "troubleshooting", "api_reference", "unknown"]
Route = Literal["generate", "rewrite", "web_search", "no_answer", "regenerate", "accept"]


class Chunk(BaseModel):
    """A retrieved chunk plus its grade."""

    chunk_id: str
    content: str
    score: float = 0.0
    source_file: str = ""
    doc_title: str = ""
    doc_url: str = ""
    section: str = ""
    breadcrumb: str = ""
    origin: Literal["corpus", "web"] = "corpus"
    grade: Literal["relevant", "irrelevant", "ungraded"] = "ungraded"
    grade_reason: str = ""


class Citation(BaseModel):
    """A numbered source backing part of the answer."""

    marker: int
    source_file: str = ""
    title: str = ""
    section: str = ""
    url: str = ""
    origin: Literal["corpus", "web"] = "corpus"
    snippet: str = ""


class GradeStats(BaseModel):
    """One round of grading, reported in the API response."""

    attempt: int = 0
    retrieved: int = 0
    kept: int = 0
    dropped: int = 0
    query: str = ""


class Step(BaseModel):
    """One node execution, for the trace."""

    node: str
    decision: str = ""
    detail: str = ""
    elapsed_ms: int = 0


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class GraphState(TypedDict, total=False):
    # Input -- set once
    question: str
    chat_history: list[ChatTurn]
    top_k: int
    max_retries: int

    # Query analysis
    search_query: str
    query_type: QueryType
    attempted_queries: list[str]

    # Retrieval and grading
    documents: list[Chunk]
    retry_count: int
    grade_history: list[GradeStats]

    # Generation
    generation: str
    citations: list[Citation]

    # Self-correction
    grounded: bool | None
    unsupported_claims: list[str]
    regenerated: bool
    web_search_used: bool

    # Control and observability
    route: Route
    answerable: bool
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[Step], operator.add]


def initial_state(
    question: str,
    chat_history: list[ChatTurn] | None = None,
    top_k: int = 5,
    max_retries: int = 2,
) -> GraphState:
    """Build a fully populated starting state, so no node has to guard for
    missing keys."""
    return GraphState(
        question=question,
        chat_history=chat_history or [],
        top_k=top_k,
        max_retries=max_retries,
        search_query=question,
        query_type="unknown",
        attempted_queries=[],
        documents=[],
        retry_count=0,
        grade_history=[],
        generation="",
        citations=[],
        grounded=None,
        unsupported_claims=[],
        regenerated=False,
        web_search_used=False,
        route="generate",
        answerable=True,
        warnings=[],
        trace=[],
    )


def summarize(state: GraphState) -> dict:
    """Condensed view of the run for the API response."""
    return {
        "query_type": state.get("query_type", "unknown"),
        "final_search_query": state.get("search_query", ""),
        "retries_used": state.get("retry_count", 0),
        "max_retries": state.get("max_retries", 0),
        "route_decision": state.get("route", ""),
        "web_search_used": state.get("web_search_used", False),
        "grounded": state.get("grounded"),
        "regenerated": state.get("regenerated", False),
        "answerable": state.get("answerable", True),
        "grading_rounds": [g.model_dump() for g in state.get("grade_history", [])],
        "warnings": state.get("warnings", []),
    }
