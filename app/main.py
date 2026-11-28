"""FastAPI application."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.routes import router
from app.schemas import error
from app.storage import get_feedback_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DESCRIPTION = """
A self-corrective RAG assistant over technical documentation, built as a
LangGraph `StateGraph` and served by FastAPI.

The workflow retrieves, grades each chunk with an LLM, and routes on the result:
generate when relevant context was found, rewrite and retry when it wasn't, fall
back to web search when the retries run out, and admit it doesn't know rather
than guess. Answers are then checked against their own context.

Every /query response includes what the workflow did -- see `workflow` and
`trace`. GET /graph draws the whole thing.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    get_feedback_store()  # create the SQLite tables

    logger.info("model=%s embeddings=%s", settings.llm_model, settings.embedding_model)
    if not settings.openai_api_key:
        logger.warning("OPENAI_API_KEY is not set -- /query will return 503 until it is")
    if not settings.web_search_available:
        logger.info("web-search fallback disabled (no TAVILY_API_KEY)")
    yield


app = FastAPI(
    title="RAG Technical Documentation Assistant",
    description=DESCRIPTION,
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Return validation errors in the same shape as every other error."""
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    message = first.get("msg", "invalid request")
    return JSONResponse(
        status_code=422,  # the literal, since Starlette renamed the constant
        content=error(
            "validation_error",
            f"{field}: {message}" if field else message,
            "See /docs for the expected request shape.",
        ),
    )


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    """Log the detail, return only the type -- exception text can leak internals."""
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content=error("internal_error", type(exc).__name__, "Check the server logs."),
    )
