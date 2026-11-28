"""Request and response models for the API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# --- /query ---
class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    session_id: str = Field(default="", max_length=128)
    top_k: int | None = Field(default=None, ge=1, le=20)
    max_retries: int | None = Field(
        default=None, ge=0, le=5, description="0 turns off the self-correction loop."
    )
    include_trace: bool = True

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("question must have at least 3 non-space characters")
        return cleaned


class CitationOut(BaseModel):
    marker: int
    title: str = ""
    source_file: str = ""
    section: str = ""
    url: str = ""
    origin: Literal["corpus", "web"] = "corpus"
    snippet: str = ""


class SourceOut(BaseModel):
    chunk_id: str
    title: str = ""
    source_file: str = ""
    section: str = ""
    url: str = ""
    score: float = 0.0
    origin: Literal["corpus", "web"] = "corpus"
    grade: str = "ungraded"
    grade_reason: str = ""


class GradingRound(BaseModel):
    attempt: int
    retrieved: int
    kept: int
    dropped: int
    query: str = ""


class WorkflowInfo(BaseModel):
    """What the graph actually did."""

    query_type: str
    final_search_query: str
    retries_used: int
    max_retries: int
    route_decision: str
    web_search_used: bool
    grounded: bool | None = None
    regenerated: bool = False
    answerable: bool = True
    grading_rounds: list[GradingRound] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TraceStep(BaseModel):
    node: str
    decision: str = ""
    detail: str = ""
    elapsed_ms: int = 0


class QueryResponse(BaseModel):
    request_id: str = Field(description="Pass this to POST /feedback.")
    question: str
    answer: str
    answerable: bool
    citations: list[CitationOut] = Field(default_factory=list)
    sources: list[SourceOut] = Field(default_factory=list)
    workflow: WorkflowInfo
    trace: list[TraceStep] = Field(default_factory=list)
    elapsed_ms: int


# --- /ingest ---
class IngestRequest(BaseModel):
    urls: list[str] = Field(default_factory=list, max_length=20)
    reingest_corpus: bool = False

    @model_validator(mode="after")
    def something_to_do(self):
        if not self.urls and not self.reingest_corpus:
            raise ValueError("provide `urls`, or set `reingest_corpus` to true")
        return self


class IngestedDocument(BaseModel):
    source_file: str
    title: str = ""
    url: str = ""
    chunks: int
    chunks_with_code: int = 0
    avg_chunk_chars: int = 0
    replaced_chunks: int = 0


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_added: int
    documents: list[IngestedDocument] = Field(default_factory=list)
    skipped: list[dict] = Field(default_factory=list)
    total_chunks_in_index: int


# --- /documents ---
class DocumentOut(BaseModel):
    source_file: str
    title: str = ""
    url: str = ""
    category: str = ""
    chunk_count: int
    section_count: int
    total_chars: int


class DocumentListResponse(BaseModel):
    document_count: int
    chunk_count: int
    embedding_model: str
    documents: list[DocumentOut] = Field(default_factory=list)


# --- /feedback ---
class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)


class FeedbackResponse(BaseModel):
    feedback_id: int
    request_id: str
    rating: str
    message: str


class FeedbackStatsResponse(BaseModel):
    queries_logged: int
    feedback_total: int
    thumbs_up: int
    thumbs_down: int
    satisfaction_rate: float | None = None


# --- misc ---
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    indexed_chunks: int
    indexed_documents: int
    llm_configured: bool
    web_search_enabled: bool
    grounding_check_enabled: bool
    active_sessions: int
    detail: str = ""


class ErrorResponse(BaseModel):
    error: str
    detail: str = ""
    hint: str = ""


def error(name: str, detail: str = "", hint: str = "") -> dict:
    return {"error": name, "detail": detail, "hint": hint}
