"""Shared fixtures. Nothing here touches the network."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.rag.graph import Pipeline, build_graph  # noqa: E402
from app.storage import FeedbackStore, SessionStore  # noqa: E402
from tests.stubs import StubLLM, StubVectorStore, make_document  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    """Isolated settings with web search off."""
    return Settings(
        openai_api_key="test-key",
        tavily_api_key="",
        enable_web_search=False,
        enable_grounding_check=True,
        chroma_dir=tmp_path / "chroma",
        corpus_dir=tmp_path / "corpus",
        feedback_db=tmp_path / "feedback.db",
        top_k=3,
        max_retries=2,
    )


@pytest.fixture
def documents():
    return [
        make_document("Field validators run before or after parsing.", chunk_id="c1"),
        make_document(
            "Model validators run on the whole model.",
            chunk_id="c2",
            section="Model validators",
        ),
    ]


@pytest.fixture
def store(documents):
    return StubVectorStore(documents=list(documents))


@pytest.fixture
def llm():
    return StubLLM()


@pytest.fixture
def graph(llm, store, settings):
    return build_graph(llm, store, settings)


@pytest.fixture
def pipeline(llm, store, settings):
    return Pipeline(llm=llm, store=store, settings=settings)


@pytest.fixture
def feedback_store(tmp_path):
    return FeedbackStore(tmp_path / "feedback.db")


@pytest.fixture
def client(pipeline, store, settings, feedback_store):
    """TestClient with every external dependency overridden."""
    from fastapi.testclient import TestClient

    from app import routes
    from app.main import app

    sessions = SessionStore()
    app.dependency_overrides = {
        routes.pipeline_dep: lambda: pipeline,
        routes.store_dep: lambda: store,
        routes.settings_dep: lambda: settings,
        routes.feedback_dep: lambda: feedback_store,
        routes.sessions_dep: lambda: sessions,
    }

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
