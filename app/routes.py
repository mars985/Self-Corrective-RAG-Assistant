"""All API endpoints."""

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from app.config import Settings, get_settings
from app.rag.graph import Pipeline, get_pipeline, graph_mermaid
from app.rag.ingest import (
    MAX_UPLOAD_BYTES,
    IngestError,
    ingest_corpus,
    ingest_documents,
    load_text,
    load_url,
)
from app.rag.llm import LLMUnavailable
from app.rag.store import VectorStore, get_store
from app.schemas import (
    DocumentListResponse,
    DocumentOut,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackStatsResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    error,
)
from app.storage import FeedbackStore, SessionStore, get_feedback_store, get_session_store

logger = logging.getLogger(__name__)
router = APIRouter()


# --- dependencies (overridden in tests) ---
def settings_dep() -> Settings:
    return get_settings()


def store_dep() -> VectorStore:
    return get_store()


def pipeline_dep() -> Pipeline:
    return get_pipeline()


def feedback_dep() -> FeedbackStore:
    return get_feedback_store()


def sessions_dep() -> SessionStore:
    return get_session_store()


def require_ready(
    store: VectorStore = Depends(store_dep), settings: Settings = Depends(settings_dep)
):
    """503 when the service is up but can't answer yet -- the fix is an operator
    action, so say which one."""
    if not settings.openai_api_key:
        raise HTTPException(
            503,
            error(
                "llm_not_configured",
                "No OPENAI_API_KEY is set, so the workflow cannot call a model.",
                "Copy .env.example to .env and add a key from "
                "https://platform.openai.com/api-keys",
            ),
        )
    if store.is_empty():
        raise HTTPException(
            503,
            error(
                "index_empty",
                "No documents are indexed, so retrieval would return nothing.",
                'Run `python -m scripts.ingest`, or POST /ingest with {"reingest_corpus": true}',
            ),
        )


# --- /query ---
@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["query"],
    dependencies=[Depends(require_ready)],
    responses={503: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
)
async def post_query(
    payload: QueryRequest,
    pipeline: Pipeline = Depends(pipeline_dep),
    feedback: FeedbackStore = Depends(feedback_dep),
    sessions: SessionStore = Depends(sessions_dep),
):
    """Ask a question. Returns the answer, citations and the workflow trace."""
    history = sessions.history(payload.session_id)

    try:
        result = await pipeline.answer(
            payload.question,
            chat_history=history,
            top_k=payload.top_k,
            max_retries=payload.max_retries,
            include_trace=payload.include_trace,
        )
    except LLMUnavailable as exc:
        raise HTTPException(503, error("llm_not_configured", str(exc))) from exc
    except Exception as exc:
        logger.exception("query failed")
        raise HTTPException(
            502, error("workflow_failed", f"{type(exc).__name__}: {exc}")
        ) from exc

    feedback.log_query(result)
    if payload.session_id and result["answerable"]:
        sessions.append(payload.session_id, payload.question, result["answer"])

    return QueryResponse(**result)


# --- /ingest ---
@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=201,
    tags=["ingest"],
    responses={400: {"model": ErrorResponse}, 415: {"model": ErrorResponse}},
)
async def post_ingest(
    request: Request,
    store: VectorStore = Depends(store_dep),
    settings: Settings = Depends(settings_dep),
):
    """Index documents from file uploads (`files`) or JSON `{"urls": [...]}` /
    `{"reingest_corpus": true}`. Re-ingesting replaces a document's chunks.
    """
    content_type = (request.headers.get("content-type") or "").lower()
    skipped: list[dict] = []

    try:
        if content_type.startswith("multipart/form-data"):
            documents = await _read_uploads(request)
        elif content_type.startswith("application/json"):
            payload = await _read_json(request)
            if payload.reingest_corpus:
                report = await asyncio.to_thread(ingest_corpus, store, settings)
                return IngestResponse(**report.as_dict(), total_chunks_in_index=store.count())
            documents, skipped = await _fetch_urls(payload.urls)
        else:
            raise HTTPException(
                415,
                error(
                    "unsupported_content_type",
                    f"got '{content_type or 'none'}'",
                    "Send application/json with {'urls': [...]} or multipart/form-data "
                    "with a 'files' field.",
                ),
            )
    except IngestError as exc:
        raise HTTPException(400, error("ingest_failed", str(exc))) from exc

    report = await asyncio.to_thread(ingest_documents, documents, store, settings)
    report.skipped.extend(skipped)
    return IngestResponse(**report.as_dict(), total_chunks_in_index=store.count())


async def _read_uploads(request: Request):
    form = await request.form()
    uploads = [f for f in form.getlist("files") if hasattr(f, "read")]
    if not uploads:
        raise IngestError("no files found; use the field name 'files'")

    documents = []
    for upload in uploads:
        raw = await upload.read()
        if len(raw) > MAX_UPLOAD_BYTES:
            raise IngestError(
                f"'{upload.filename}' is {len(raw) // 1024} KB; limit is "
                f"{MAX_UPLOAD_BYTES // 1024} KB"
            )
        documents.append(load_text(upload.filename or "upload.md", raw))
    return documents


async def _read_json(request: Request) -> IngestRequest:
    from pydantic import ValidationError

    try:
        body = await request.json()
    except Exception as exc:
        raise IngestError(f"body is not valid JSON: {exc}") from exc
    try:
        return IngestRequest.model_validate(body)
    except ValidationError as exc:
        raise IngestError(exc.errors()[0]["msg"]) from exc


async def _fetch_urls(urls: list[str]):
    """Fetch URLs concurrently. One bad URL shouldn't sink the whole batch."""

    async def fetch(url: str):
        try:
            return await asyncio.to_thread(load_url, url), None
        except IngestError as exc:
            return None, {"source": url, "reason": str(exc)}

    results = await asyncio.gather(*(fetch(u) for u in urls))
    documents = [doc for doc, _ in results if doc]
    failures = [err for _, err in results if err]

    if not documents:
        raise IngestError("; ".join(f["reason"] for f in failures) or "no documents loaded")
    return documents, failures


# --- /documents ---
@router.get("/documents", response_model=DocumentListResponse, tags=["documents"])
async def get_documents(
    store: VectorStore = Depends(store_dep), settings: Settings = Depends(settings_dep)
):
    """List what's indexed. An empty corpus is a valid answer here, not an error
    -- unlike /query, where it's fatal."""
    documents = store.list_documents()
    return DocumentListResponse(
        document_count=len(documents),
        chunk_count=store.count(),
        embedding_model=settings.embedding_model,
        documents=[DocumentOut(**d.as_dict()) for d in documents],
    )


@router.delete(
    "/documents/{source_file}", tags=["documents"], responses={404: {"model": ErrorResponse}}
)
async def delete_document(source_file: str, store: VectorStore = Depends(store_dep)):
    removed = store.delete_source(source_file)
    if removed == 0:
        raise HTTPException(
            404,
            error(
                "document_not_found",
                f"no indexed document named '{source_file}'",
                "GET /documents lists the valid names.",
            ),
        )
    return {"source_file": source_file, "chunks_removed": removed}


# --- /feedback ---
@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=201,
    tags=["feedback"],
    responses={404: {"model": ErrorResponse}},
)
async def post_feedback(
    payload: FeedbackRequest, store: FeedbackStore = Depends(feedback_dep)
):
    """Rate an answer by its request_id. Unknown ids return 404."""
    if not store.query_exists(payload.request_id):
        raise HTTPException(
            404,
            error(
                "unknown_request_id",
                f"no logged query with request_id '{payload.request_id}'",
                "Use the request_id returned by POST /query.",
            ),
        )

    feedback_id = store.add_feedback(payload.request_id, payload.rating, payload.comment)
    return FeedbackResponse(
        feedback_id=feedback_id,
        request_id=payload.request_id,
        rating=payload.rating,
        message="feedback recorded",
    )


@router.get("/feedback/stats", response_model=FeedbackStatsResponse, tags=["feedback"])
async def feedback_stats(store: FeedbackStore = Depends(feedback_dep)):
    return FeedbackStatsResponse(**store.stats())


@router.get("/feedback", tags=["feedback"])
async def list_feedback(
    limit: int = Query(default=50, ge=1, le=500),
    store: FeedbackStore = Depends(feedback_dep),
):
    entries = store.list_feedback(limit)
    return {"count": len(entries), "feedback": entries}


# --- system ---
@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(
    store: VectorStore = Depends(store_dep),
    settings: Settings = Depends(settings_dep),
    sessions: SessionStore = Depends(sessions_dep),
):
    """'degraded' means up but unable to answer, with the reason."""
    chunks = store.count()
    problems = []
    if not settings.openai_api_key:
        problems.append("OPENAI_API_KEY is not set")
    if chunks == 0:
        problems.append("no documents indexed (run `python -m scripts.ingest`)")

    return HealthResponse(
        status="ok" if not problems else "degraded",
        indexed_chunks=chunks,
        indexed_documents=len(store.list_documents()) if chunks else 0,
        llm_configured=bool(settings.openai_api_key),
        web_search_enabled=settings.web_search_available,
        grounding_check_enabled=settings.enable_grounding_check,
        active_sessions=sessions.active_sessions(),
        detail="; ".join(problems),
    )


@router.get("/graph", response_class=PlainTextResponse, tags=["system"])
async def graph_diagram():
    """The workflow as a Mermaid diagram."""
    return graph_mermaid()


@router.delete("/sessions/{session_id}", tags=["system"])
async def clear_session(session_id: str, sessions: SessionStore = Depends(sessions_dep)):
    return {"session_id": session_id, "cleared": sessions.clear(session_id)}


@router.get("/", tags=["system"])
async def root():
    return {
        "service": "RAG Technical Documentation Assistant",
        "docs": "/docs",
        "graph": "/graph",
        "health": "/health",
        "endpoints": {
            "POST /query": "ask a question",
            "POST /ingest": "index files or URLs",
            "GET /documents": "list indexed documents",
            "POST /feedback": "rate an answer",
        },
    }
