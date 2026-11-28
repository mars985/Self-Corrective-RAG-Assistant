"""API contract tests: status codes, validation, and response shape."""

from __future__ import annotations



# --- POST /query ---------------------------------------------------------
def test_query_returns_answer_with_workflow_detail(client):
    response = client.post("/query", json={"question": "How do validators work?"})
    assert response.status_code == 200

    body = response.json()
    assert body["answer"]
    assert body["answerable"] is True
    assert body["request_id"]
    assert body["citations"][0]["source_file"] == "pydantic_validators.md"
    assert body["workflow"]["retries_used"] == 0
    assert body["workflow"]["route_decision"] == "accept"
    assert [s["node"] for s in body["trace"]][0] == "analyze_query"


def test_query_can_omit_the_trace(client):
    response = client.post(
        "/query", json={"question": "How do validators work?", "include_trace": False}
    )
    assert response.json()["trace"] == []


def test_query_rejects_a_blank_question(client):
    response = client.post("/query", json={"question": "   "})
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_query_rejects_an_out_of_range_top_k(client):
    response = client.post("/query", json={"question": "valid question", "top_k": 99})
    assert response.status_code == 422


def test_query_on_an_empty_index_returns_503_with_a_fix(client, store):
    store.documents = []
    response = client.post("/query", json={"question": "How do validators work?"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["error"] == "index_empty"
    assert "scripts.ingest" in detail["hint"]


def test_query_without_an_api_key_returns_503(client, settings, store):
    settings.openai_api_key = ""
    response = client.post("/query", json={"question": "How do validators work?"})

    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "llm_not_configured"


def test_follow_up_question_receives_the_session_history(client, llm):
    """The second question's analysis prompt must carry the first exchange."""
    client.post("/query", json={"question": "How do validators work?", "session_id": "s1"})
    llm.prompts.clear()

    second = client.post(
        "/query", json={"question": "What about the model level?", "session_id": "s1"}
    )
    assert second.status_code == 200

    analysis_prompt = llm.prompts[0]
    assert "Conversation so far:" in analysis_prompt
    assert "How do validators work?" in analysis_prompt

    assert client.delete("/sessions/s1").json()["cleared"] is True


def test_history_is_isolated_between_sessions(client, llm):
    client.post("/query", json={"question": "How do validators work?", "session_id": "s1"})
    llm.prompts.clear()

    client.post("/query", json={"question": "Unrelated question?", "session_id": "s2"})

    assert "Conversation so far:" not in llm.prompts[0]


def test_a_query_without_a_session_id_carries_no_history(client, llm):
    client.post("/query", json={"question": "How do validators work?"})
    llm.prompts.clear()

    client.post("/query", json={"question": "And the model level?"})

    assert "Conversation so far:" not in llm.prompts[0]


# --- GET /documents ------------------------------------------------------
def test_documents_lists_the_indexed_corpus(client):
    body = client.get("/documents").json()

    assert body["document_count"] == 1
    assert body["chunk_count"] == 2
    assert body["documents"][0]["source_file"] == "pydantic_validators.md"
    assert body["documents"][0]["section_count"] == 2


def test_documents_on_an_empty_index_is_200_not_an_error(client, store):
    store.documents = []
    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["document_count"] == 0


def test_deleting_an_unknown_document_is_404(client):
    response = client.delete("/documents/nope.md")
    assert response.status_code == 404
    assert response.json()["detail"]["error"] == "document_not_found"


def test_deleting_an_indexed_document_removes_its_chunks(client):
    response = client.delete("/documents/pydantic_validators.md")
    assert response.status_code == 200
    assert response.json()["chunks_removed"] == 2


# --- POST /feedback ------------------------------------------------------
def test_feedback_requires_a_known_request_id(client):
    response = client.post(
        "/feedback", json={"request_id": "does-not-exist", "rating": "up"}
    )
    assert response.status_code == 404
    assert response.json()["detail"]["error"] == "unknown_request_id"


def test_feedback_is_recorded_against_a_real_query(client):
    request_id = client.post(
        "/query", json={"question": "How do validators work?"}
    ).json()["request_id"]

    response = client.post(
        "/feedback",
        json={"request_id": request_id, "rating": "down", "comment": "too vague"},
    )
    assert response.status_code == 201
    assert response.json()["feedback_id"] > 0

    stats = client.get("/feedback/stats").json()
    assert stats["thumbs_down"] == 1
    assert stats["satisfaction_rate"] == 0.0


def test_feedback_rejects_an_invalid_rating(client):
    response = client.post(
        "/feedback", json={"request_id": "x", "rating": "sideways"}
    )
    assert response.status_code == 422


# --- POST /ingest --------------------------------------------------------
def test_ingest_rejects_an_unsupported_content_type(client):
    response = client.post(
        "/ingest", content=b"raw", headers={"content-type": "text/plain"}
    )
    assert response.status_code == 415
    assert response.json()["detail"]["error"] == "unsupported_content_type"


def test_ingest_rejects_an_empty_json_body(client):
    response = client.post("/ingest", json={})
    assert response.status_code == 400


def test_ingest_accepts_an_uploaded_markdown_file(client, store):
    content = b"# Unions\n\n## Smart mode\n\nUnions are validated in smart mode.\n"
    response = client.post(
        "/ingest", files={"files": ("unions.md", content, "text/markdown")}
    )

    assert response.status_code == 201
    body = response.json()
    assert body["documents_ingested"] == 1
    assert body["chunks_added"] >= 1
    assert body["documents"][0]["source_file"] == "unions.md"


def test_ingest_rejects_an_unsupported_file_extension(client):
    response = client.post(
        "/ingest", files={"files": ("data.pdf", b"%PDF-1.4", "application/pdf")}
    )
    assert response.status_code == 400
    assert "unsupported file type" in response.json()["detail"]["detail"]


def test_reingesting_a_document_replaces_rather_than_duplicates(client, store):
    content = b"# Unions\n\nUnions are validated in smart mode.\n"
    first = client.post("/ingest", files={"files": ("unions.md", content, "text/markdown")})
    after_first = first.json()["total_chunks_in_index"]

    second = client.post("/ingest", files={"files": ("unions.md", content, "text/markdown")})
    assert second.json()["total_chunks_in_index"] == after_first
    assert second.json()["documents"][0]["replaced_chunks"] > 0


# --- system --------------------------------------------------------------
def test_health_reports_ok_when_ready(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["indexed_chunks"] == 2
    assert body["llm_configured"] is True
    assert body["web_search_enabled"] is False


def test_health_reports_degraded_with_the_reason(client, store, settings):
    store.documents = []
    settings.openai_api_key = ""
    body = client.get("/health").json()

    assert body["status"] == "degraded"
    assert "OPENAI_API_KEY" in body["detail"]
    assert "no documents indexed" in body["detail"]


def test_graph_endpoint_returns_mermaid_with_branch_labels(client):
    text = client.get("/graph").text

    assert text.startswith("graph TD")
    assert "grade_documents" in text
    assert "retries used" in text


def test_root_lists_the_endpoints(client):
    body = client.get("/").json()
    assert "POST /query" in body["endpoints"]


def test_provider_settings_reach_clients(settings):
    """OPENAI_BASE_URL and the rate-limit knobs must reach the real clients."""
    from app.rag.llm import LLMClient
    from app.rag.store import VectorStore

    s = settings.model_copy(
        update={
            "openai_base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_max_retries": 6,
            "embedding_batch_size": 50,
        }
    )
    model = LLMClient(s).model
    assert str(model.openai_api_base).startswith("https://generativelanguage")
    assert model.max_retries == 6

    emb = VectorStore(s).store._embedding_function
    assert emb.chunk_size == 50
    assert emb.check_embedding_ctx_length is False


def test_embedding_throttle_waits_when_window_full(settings, monkeypatch):
    """A full 60s window must make add() sleep before the next batch."""
    from app.rag import store as store_mod

    s = settings.model_copy(update={"embedding_texts_per_minute": 10})
    vs = store_mod.VectorStore(s)
    clock = {"t": 1000.0}
    slept = []
    monkeypatch.setattr(store_mod.time, "monotonic", lambda: clock["t"])

    def fake_sleep(sec):
        slept.append(sec)
        clock["t"] += sec

    monkeypatch.setattr(store_mod.time, "sleep", fake_sleep)
    vs._throttle(8)
    assert slept == []
    vs._throttle(5)  # 8 + 5 > 10 -> wait for the first batch to age out
    assert len(slept) == 1 and 60 <= slept[0] <= 61
