"""The LangGraph workflow.

    analyze_query -> retrieve -> grade_documents -+-> generate -> check_grounding -> END
                        ^                         |      ^                |
                        |                         |      +----------------+ (regenerate, once)
                        +-- rewrite_query <--------+
                                                  +-> web_search -> generate
                                                  +-> no_answer -> END

retry_count bounds the retrieval loop and the `regenerated` flag bounds the
generation loop, so every run terminates.
"""

import time
import uuid

from langgraph.graph import END, StateGraph

from app.config import Settings, get_settings
from app.rag.llm import LLMClient
from app.rag.nodes import Nodes
from app.rag.state import ChatTurn, GraphState, initial_state, summarize
from app.rag.store import VectorStore, get_store

# Well above the longest legal path (~13 steps), so hitting it means a bug.
RECURSION_LIMIT = 30


def build_graph(llm: LLMClient, store: VectorStore, settings: Settings):
    """Wire up and compile the workflow."""
    nodes = Nodes(llm, store, settings)
    builder = StateGraph(GraphState)

    builder.add_node("analyze_query", nodes.analyze_query)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("grade_documents", nodes.grade_documents)
    builder.add_node("rewrite_query", nodes.rewrite_query)
    builder.add_node("web_search", nodes.web_search)
    builder.add_node("generate", nodes.generate)
    builder.add_node("check_grounding", nodes.check_grounding)
    builder.add_node("no_answer", nodes.no_answer)

    builder.set_entry_point("analyze_query")
    builder.add_edge("analyze_query", "retrieve")
    builder.add_edge("retrieve", "grade_documents")

    # The grading node already decided the route, so the edge just reads it.
    builder.add_conditional_edges(
        "grade_documents",
        lambda state: state.get("route", "no_answer"),
        {
            "generate": "generate",
            "rewrite": "rewrite_query",
            "web_search": "web_search",
            "no_answer": "no_answer",
        },
    )
    builder.add_edge("rewrite_query", "retrieve")  # the retry loop

    builder.add_conditional_edges(
        "web_search",
        lambda state: state.get("route", "no_answer"),
        {"generate": "generate", "no_answer": "no_answer"},
    )

    builder.add_edge("generate", "check_grounding")
    builder.add_conditional_edges(
        "check_grounding",
        lambda state: state.get("route", "accept"),
        {"accept": END, "regenerate": "generate"},
    )
    builder.add_edge("no_answer", END)

    return builder.compile()


class Pipeline:
    """Runs the graph and shapes the result for the API."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        store: VectorStore | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)
        self.store = store or get_store()
        self.graph = build_graph(self.llm, self.store, self.settings)

    async def answer(
        self,
        question: str,
        chat_history: list[ChatTurn] | None = None,
        top_k: int | None = None,
        max_retries: int | None = None,
        include_trace: bool = True,
    ) -> dict:
        start = time.perf_counter()
        state = initial_state(
            question,
            chat_history=chat_history,
            top_k=top_k or self.settings.top_k,
            max_retries=self.settings.max_retries if max_retries is None else max_retries,
        )

        final = await self.graph.ainvoke(state, config={"recursion_limit": RECURSION_LIMIT})
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        result = {
            "request_id": uuid.uuid4().hex[:12],
            "question": question,
            "answer": final.get("generation", ""),
            "answerable": final.get("answerable", True),
            "citations": [c.model_dump() for c in final.get("citations", [])],
            "sources": [
                {
                    "chunk_id": c.chunk_id,
                    "title": c.doc_title,
                    "source_file": c.source_file,
                    "section": c.section,
                    "url": c.doc_url,
                    "score": c.score,
                    "origin": c.origin,
                    "grade": c.grade,
                    "grade_reason": c.grade_reason,
                }
                for c in final.get("documents", [])
            ],
            "workflow": summarize(final),
            "elapsed_ms": elapsed_ms,
        }
        if include_trace:
            result["trace"] = [s.model_dump() for s in final.get("trace", [])]
        return result


_pipeline: Pipeline | None = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline()
    return _pipeline


def graph_mermaid() -> str:
    """Diagram for GET /graph. Written by hand so the branch conditions are
    labelled -- the auto-generated version can't explain why each branch fires."""
    return """graph TD
    START([user question]) --> A[analyze_query]
    A --> R[retrieve]
    R --> G{{grade_documents}}

    G -->|relevant chunks kept| GEN[generate]
    G -->|none relevant, retries left| RW[rewrite_query]
    G -->|none relevant, retries used, web on| WS[web_search]
    G -->|none relevant, retries used| NA[no_answer]

    RW -->|loop back| R
    WS -->|results| GEN
    WS -->|nothing| NA

    GEN --> CG{{check_grounding}}
    CG -->|grounded| END([answer + sources])
    CG -->|unsupported claims, max 1 retry| GEN
    NA --> END
"""
