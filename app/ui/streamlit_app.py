"""Streamlit chat UI that shows each answer and the path the graph took.

    streamlit run app/ui/streamlit_app.py
"""

from __future__ import annotations

import uuid

import httpx
import streamlit as st

DEFAULT_API = "http://127.0.0.1:8000"
TIMEOUT = 120.0

st.set_page_config(page_title="Docs RAG Assistant", page_icon="📚", layout="wide")

NODE_ICONS = {
    "analyze_query": "🔍",
    "retrieve": "📥",
    "grade_documents": "⚖️",
    "rewrite_query": "✏️",
    "web_search": "🌐",
    "generate": "✍️",
    "check_grounding": "🔎",
    "no_answer": "🤷",
}


def api_get(base: str, path: str):
    try:
        response = httpx.get(f"{base}{path}", timeout=TIMEOUT)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)


def api_post(base: str, path: str, payload: dict):
    try:
        response = httpx.post(f"{base}{path}", json=payload, timeout=TIMEOUT)
        if response.status_code >= 400:
            detail = response.json().get("detail", {})
            if isinstance(detail, dict):
                return None, f"{detail.get('detail', response.text)} {detail.get('hint', '')}"
            return None, response.text
        return response.json(), None
    except Exception as exc:
        return None, str(exc)


# --- session state -------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- sidebar -------------------------------------------------------------
with st.sidebar:
    st.title("📚 Docs RAG")
    api_base = st.text_input("API base URL", value=DEFAULT_API).rstrip("/")

    health, error = api_get(api_base, "/health")
    if error:
        st.error(f"API unreachable\n\n{error}")
        st.caption("Start it with `uvicorn app.main:app --reload`")
    else:
        ok = health["status"] == "ok"
        st.success("Service ready") if ok else st.warning(f"Degraded: {health['detail']}")
        cols = st.columns(2)
        cols[0].metric("Documents", health["indexed_documents"])
        cols[1].metric("Chunks", health["indexed_chunks"])
        st.caption(
            f"web search: {'on' if health['web_search_enabled'] else 'off'} · "
            f"grounding check: {'on' if health['grounding_check_enabled'] else 'off'}"
        )

    st.divider()
    st.subheader("Retrieval")
    top_k = st.slider("Chunks per attempt (top_k)", 1, 12, 5)
    max_retries = st.slider(
        "Rewrite retries", 0, 4, 2,
        help="0 disables the self-correction loop -- useful for seeing what it buys you.",
    )

    st.divider()
    docs, _ = api_get(api_base, "/documents")
    if docs and docs["documents"]:
        st.subheader("Indexed corpus")
        for doc in docs["documents"]:
            st.caption(f"**{doc['title']}** · {doc['chunk_count']} chunks · {doc['category']}")

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        httpx.delete(f"{api_base}/sessions/{st.session_state.session_id}", timeout=10)
        st.session_state.messages = []
        st.session_state.session_id = uuid.uuid4().hex[:12]
        st.rerun()
    st.caption(f"session `{st.session_state.session_id}`")


# --- rendering helpers ---------------------------------------------------
def render_workflow(result: dict) -> None:
    workflow = result["workflow"]
    trace = result.get("trace", [])

    path = " → ".join(
        f"{NODE_ICONS.get(s['node'], '•')} {s['node']}" for s in trace
    )
    st.caption(f"**Path taken:** {path}")

    cols = st.columns(4)
    cols[0].metric("Query type", workflow["query_type"])
    cols[1].metric(
        "Rewrites used", f"{workflow['retries_used']}/{workflow['max_retries']}"
    )
    grounded = workflow.get("grounded")
    cols[2].metric(
        "Grounded", {True: "yes", False: "no", None: "n/a"}[grounded]
    )
    cols[3].metric("Latency", f"{result['elapsed_ms'] / 1000:.1f}s")

    if workflow["retries_used"]:
        st.info(
            f"The first retrieval found nothing relevant, so the query was "
            f"rewritten {workflow['retries_used']} time(s) before answering."
        )
    if workflow.get("web_search_used"):
        st.warning("Answered from web search results, not the indexed corpus.")
    for warning in workflow.get("warnings", []):
        st.caption(f"⚠️ {warning}")

    with st.expander("Grading rounds"):
        for round_ in workflow["grading_rounds"]:
            st.markdown(
                f"**Attempt {round_['attempt'] + 1}** · query `{round_['query']}` → "
                f"retrieved {round_['retrieved']}, "
                f"kept :green[{round_['kept']}], dropped :red[{round_['dropped']}]"
            )
        st.caption(
            "Each retrieved chunk is graded independently by an LLM; only the "
            "chunks kept here reach the answer."
        )

    with st.expander("Node trace"):
        for step in trace:
            st.text(
                f"{NODE_ICONS.get(step['node'], '•')} {step['node']:<18} "
                f"{step['decision']:<14} {step['elapsed_ms']:>5}ms   {step['detail']}"
            )


def render_sources(result: dict) -> None:
    citations = result.get("citations", [])
    if citations:
        st.markdown("**Cited sources**")
        for citation in citations:
            title = f"[{citation['marker']}] {citation['title']}"
            if citation["section"]:
                title += f" › {citation['section']}"
            with st.expander(title):
                st.markdown(f"> {citation['snippet']}…")
                if citation["url"]:
                    st.markdown(f"[Open source]({citation['url']})")

    rejected = [s for s in result.get("sources", []) if s["grade"] == "irrelevant"]
    if rejected:
        with st.expander(f"{len(rejected)} chunk(s) rejected by the grader"):
            for source in rejected:
                st.caption(f"**{source['section']}** — {source['grade_reason']}")


def render_feedback(result: dict, index: int) -> None:
    request_id = result["request_id"]
    key = f"fb_{request_id}"
    if st.session_state.get(key):
        st.caption(f"✓ feedback recorded ({st.session_state[key]})")
        return

    cols = st.columns([1, 1, 6])
    if cols[0].button("👍", key=f"up_{index}"):
        api_post(api_base, "/feedback", {"request_id": request_id, "rating": "up"})
        st.session_state[key] = "up"
        st.rerun()
    if cols[1].button("👎", key=f"down_{index}"):
        api_post(api_base, "/feedback", {"request_id": request_id, "rating": "down"})
        st.session_state[key] = "down"
        st.rerun()


# --- main pane -----------------------------------------------------------
st.title("Technical Documentation Assistant")
st.caption(
    "Self-corrective RAG over the Pydantic v2 documentation. "
    "Retrieval is graded, and a failed retrieval rewrites its own query before giving up."
)

if not st.session_state.messages:
    st.markdown("**Try:**")
    for example in [
        "How do I run a validator before Pydantic parses a field?",
        "What replaced `@validator` in Pydantic v2?",
        "How do I exclude a field from serialization?",
        "What is the airspeed velocity of an unladen swallow?",
    ]:
        st.caption(f"· {example}")

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("result"):
            result = message["result"]
            render_workflow(result)
            render_sources(result)
            render_feedback(result, index)

if question := st.chat_input("Ask about Pydantic v2…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, grading, generating…"):
            result, error = api_post(
                api_base,
                "/query",
                {
                    "question": question,
                    "session_id": st.session_state.session_id,
                    "top_k": top_k,
                    "max_retries": max_retries,
                },
            )
        if error:
            st.error(error)
            st.session_state.messages.append(
                {"role": "assistant", "content": f"**Error:** {error}"}
            )
        else:
            st.markdown(result["answer"])
            render_workflow(result)
            render_sources(result)
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "result": result}
            )
            st.rerun()
