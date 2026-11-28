"""Graph nodes. Each returns only the state keys it changed."""

import asyncio
import logging
import re
import time

from app.config import Settings
from app.rag import prompts
from app.rag.llm import LLMClient
from app.rag.state import Chunk, Citation, GradeStats, GraphState, Route, Step
from app.rag.store import VectorStore

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
SNIPPET_CHARS = 240
MAX_WEB_RESULTS = 3

UNVERIFIED_NOTE = (
    "\n\n---\n*Note: an automated check could not fully verify this answer "
    "against the retrieved sources. Please confirm against the cited docs.*"
)

# A broken grader keeps the chunk rather than forcing a false "I don't know".
KEEP_ON_ERROR = prompts.Relevance(grade="relevant", reason="grader unavailable; kept")

# A broken checker must not suppress a good answer.
GROUNDED_ON_ERROR = prompts.Grounding(grounded=True, reason="check unavailable")


def timed(node: str):
    """Small helper to time a node and build its trace entry."""
    start = time.perf_counter()

    def finish(decision: str = "", detail: str = "") -> Step:
        return Step(
            node=node,
            decision=decision,
            detail=detail,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
        )

    return finish


def warn(*messages: str) -> dict:
    real = [m for m in messages if m]
    return {"warnings": real} if real else {}


def decide_route(state: GraphState, kept: int, settings: Settings) -> tuple[Route, str]:
    """Where to go after grading. Rewrites are tried before web search."""
    if kept > 0:
        return "generate", f"{kept} relevant chunk(s)"

    used = state.get("retry_count", 0)
    budget = state.get("max_retries", 0)
    if used < budget:
        return "rewrite", f"nothing relevant; retry {used + 1}/{budget}"
    if settings.web_search_available and not state.get("web_search_used"):
        return "web_search", "retries used up; trying web search"
    return "no_answer", f"nothing relevant after {used} rewrite(s)"


class Nodes:
    def __init__(self, llm: LLMClient, store: VectorStore, settings: Settings):
        self.llm = llm
        self.store = store
        self.settings = settings

    # --- 1. query analysis ---
    async def analyze_query(self, state: GraphState) -> dict:
        done = timed("analyze_query")
        question = state["question"]

        fallback = prompts.Analysis(search_query=question, query_type="conceptual")
        analysis, warning = await self.llm.structured(
            prompts.analysis_messages(question, state.get("chat_history")),
            prompts.Analysis,
            fallback,
        )
        query = (analysis.search_query or question).strip()

        return {
            "search_query": query,
            "query_type": analysis.query_type,
            "attempted_queries": [query],
            "trace": [done(analysis.query_type, f"'{question}' -> '{query}'")],
            **warn(warning),
        }

    # --- 2. retrieval ---
    async def retrieve(self, state: GraphState) -> dict:
        done = timed("retrieve")
        top_k = state.get("top_k") or self.settings.top_k

        if self.store.is_empty():
            return {
                "documents": [],
                "trace": [done("empty_index", "nothing indexed")],
                **warn("The vector store is empty. Run `python -m scripts.ingest`."),
            }

        results = await asyncio.to_thread(self.store.search, state["search_query"], top_k)

        chunks = [
            Chunk(
                chunk_id=doc.metadata.get("chunk_id", "") or doc.page_content[:16],
                content=doc.page_content,
                score=score,
                source_file=doc.metadata.get("source_file", ""),
                doc_title=doc.metadata.get("doc_title", ""),
                doc_url=doc.metadata.get("doc_url", ""),
                section=doc.metadata.get("section", ""),
                breadcrumb=doc.metadata.get("breadcrumb", ""),
            )
            for doc, score in results
        ]

        top = chunks[0].score if chunks else 0
        detail = f"attempt {state.get('retry_count', 0) + 1}, top score {top:.3f}"
        return {"documents": chunks, "trace": [done(f"{len(chunks)} chunks", detail)]}

    # --- 3. grading ---
    async def grade_documents(self, state: GraphState) -> dict:
        done = timed("grade_documents")
        documents = state.get("documents", [])
        attempt = state.get("retry_count", 0)
        history = state.get("grade_history", [])

        if not documents:
            route, reason = decide_route(state, 0, self.settings)
            stats = GradeStats(attempt=attempt, query=state.get("search_query", ""))
            return {
                "documents": [],
                "grade_history": history + [stats],
                "route": route,
                "trace": [done(route, f"nothing to grade; {reason}")],
            }

        # One call per chunk, so each is judged against the question, not the others.
        outcomes = await self.llm.structured_many(
            [prompts.grading_messages(state["question"], c) for c in documents],
            prompts.Relevance,
            KEEP_ON_ERROR,
        )

        failures = 0
        for chunk, (verdict, warning) in zip(documents, outcomes):
            chunk.grade = verdict.grade
            chunk.grade_reason = verdict.reason
            if warning:
                failures += 1

        kept = [c for c in documents if c.grade == "relevant"]
        stats = GradeStats(
            attempt=attempt,
            retrieved=len(documents),
            kept=len(kept),
            dropped=len(documents) - len(kept),
            query=state.get("search_query", ""),
        )
        route, reason = decide_route(state, len(kept), self.settings)

        return {
            "documents": kept,
            "grade_history": history + [stats],
            "route": route,
            "trace": [done(route, f"kept {len(kept)}/{len(documents)}; {reason}")],
            **warn(f"{failures} chunk(s) could not be graded and were kept" if failures else ""),
        }

    # --- rewrite (loops back to retrieve) ---
    async def rewrite_query(self, state: GraphState) -> dict:
        done = timed("rewrite_query")
        question = state["question"]
        attempted = state.get("attempted_queries", [])
        retry_count = state.get("retry_count", 0) + 1

        fallback = prompts.Rewrite(query=question)
        result, warning = await self.llm.structured(
            prompts.rewrite_messages(question, attempted, state.get("query_type", "unknown")),
            prompts.Rewrite,
            fallback,
        )
        new_query = (result.query or question).strip()
        repeated = new_query.lower() in {q.lower() for q in attempted}

        return {
            "search_query": new_query,
            "attempted_queries": attempted + [new_query],
            "retry_count": retry_count,
            "documents": [],
            "trace": [done(f"retry {retry_count}", f"-> '{new_query}'")],
            **warn(warning, "the rewrite repeated an earlier query" if repeated else ""),
        }

    # --- web search fallback ---
    async def web_search(self, state: GraphState) -> dict:
        done = timed("web_search")

        if not self.settings.web_search_available:
            return {"route": "no_answer", "trace": [done("skipped", "no TAVILY_API_KEY")]}

        try:
            # The rewrites were tuned for the corpus and failed, so search the original.
            results = await asyncio.to_thread(
                _tavily_search, self.settings.tavily_api_key, state["question"]
            )
        except Exception as exc:
            logger.warning("web search failed: %s", exc)
            return {
                "route": "no_answer",
                "trace": [done("error", type(exc).__name__)],
                **warn(f"web search failed: {type(exc).__name__}"),
            }

        chunks = [
            Chunk(
                chunk_id=f"web-{i}",
                content=item.get("content", "")[:1500],
                score=round(float(item.get("score", 0)), 4),
                source_file=item.get("url", ""),
                doc_title=item.get("title") or item.get("url", ""),
                doc_url=item.get("url", ""),
                breadcrumb=item.get("title", ""),
                origin="web",
                grade="relevant",
                grade_reason="web result (not graded; Tavily ranks by relevance)",
            )
            for i, item in enumerate(results)
            if item.get("content")
        ]

        if not chunks:
            return {
                "web_search_used": True,
                "route": "no_answer",
                "trace": [done("no_results", "web search found nothing")],
            }

        return {
            "documents": chunks,
            "web_search_used": True,
            "route": "generate",
            "trace": [done("generate", f"{len(chunks)} web result(s)")],
            **warn("This answer uses web search results, not the indexed docs."),
        }

    # --- 4. generation ---
    async def generate(self, state: GraphState) -> dict:
        done = timed("generate")
        chunks = state.get("documents", [])
        unsupported = state.get("unsupported_claims", [])
        is_retry = bool(unsupported) and not state.get("regenerated", False)

        messages = prompts.generation_messages(
            state["question"],
            chunks,
            state.get("query_type", "unknown"),
            state.get("chat_history"),
        )
        if is_retry:
            claims = "\n".join(f"- {c}" for c in unsupported)
            system, human = messages
            messages = [(system[0], system[1] + prompts.REGENERATE_NOTE.format(claims=claims)), human]

        try:
            answer = (await self.llm.text(messages)).strip()
        except Exception as exc:
            return {
                "generation": (
                    "The answer could not be generated because the model call failed "
                    f"({type(exc).__name__}). The retrieved sources are listed below."
                ),
                "citations": [],
                "answerable": False,
                "trace": [done("error", type(exc).__name__)],
                **warn(f"generation failed: {exc}"),
            }

        citations = extract_citations(answer, chunks)
        return {
            "generation": answer,
            "citations": citations,
            "answerable": True,
            "regenerated": is_retry or state.get("regenerated", False),
            "unsupported_claims": [],
            "trace": [
                done(
                    "regenerated" if is_retry else "answered",
                    f"{len(answer)} chars, {len(citations)} citation(s)",
                )
            ],
            **warn("the answer cited no sources" if chunks and not citations else ""),
        }

    # --- grounding check ---
    async def check_grounding(self, state: GraphState) -> dict:
        done = timed("check_grounding")
        chunks = state.get("documents", [])
        answer = state.get("generation", "")

        if not self.settings.enable_grounding_check or not chunks or not answer:
            return {"grounded": None, "route": "accept", "trace": [done("accept", "skipped")]}

        verdict, warning = await self.llm.structured(
            prompts.grounding_messages(state["question"], answer, chunks),
            prompts.Grounding,
            GROUNDED_ON_ERROR,
        )

        if verdict.grounded:
            return {
                "grounded": True,
                "route": "accept",
                "trace": [done("accept", verdict.reason or "grounded")],
                **warn(warning),
            }

        claims = verdict.unsupported_claims[:5]

        # Regenerate at most once; a third pass rarely fixes it.
        if state.get("regenerated", False):
            return {
                "grounded": False,
                "generation": answer + UNVERIFIED_NOTE,
                "route": "accept",
                "trace": [done("accept", "still ungrounded; returned with a note")],
                **warn("answer stayed ungrounded after one retry; added a caveat"),
            }

        return {
            "grounded": False,
            "unsupported_claims": claims,
            "route": "regenerate",
            "trace": [done("regenerate", f"{len(claims)} unsupported claim(s)")],
            **warn(warning),
        }

    # --- terminal: honest failure ---
    async def no_answer(self, state: GraphState) -> dict:
        done = timed("no_answer")
        attempted = state.get("attempted_queries", [])
        history = state.get("grade_history", [])
        examined = sum(g.retrieved for g in history)

        lines = [
            "I could not find information in the indexed documentation to answer "
            "this question confidently, so I would rather say so than guess.",
            "",
            "**What I tried:**",
        ]
        lines += [f"{i}. Searched for: `{q}`" for i, q in enumerate(attempted, 1)]

        if examined:
            lines.append(
                f"\nI examined {examined} passage(s) across {len(history)} round(s); "
                "none were judged relevant."
            )
        else:
            lines.append("\nNo passages were retrieved -- the index may be empty.")

        lines.append(
            "\n**What might help:** rephrase using the library's own terms, ask about "
            "a narrower topic, or add a relevant document via `POST /ingest`."
        )

        return {
            "generation": "\n".join(lines),
            "citations": [],
            "answerable": False,
            "route": "no_answer",
            "trace": [done("no_answer", f"{len(attempted)} queries, {examined} passages")],
        }


def extract_citations(answer: str, chunks: list[Chunk]) -> list[Citation]:
    """Map the [n] markers the model actually used back to their chunks."""
    citations = []
    for marker in sorted({int(m) for m in CITATION_RE.findall(answer)}):
        if not 1 <= marker <= len(chunks):
            continue  # model made up a number; drop it rather than mis-attribute
        chunk = chunks[marker - 1]
        body = chunk.content
        if chunk.breadcrumb and body.startswith(chunk.breadcrumb):
            body = body[len(chunk.breadcrumb) :].lstrip()
        citations.append(
            Citation(
                marker=marker,
                source_file=chunk.source_file,
                title=chunk.doc_title,
                section=chunk.section,
                url=chunk.doc_url,
                origin=chunk.origin,
                snippet=body[:SNIPPET_CHARS].strip(),
            )
        )
    return citations


def _tavily_search(api_key: str, query: str) -> list[dict]:
    from tavily import TavilyClient

    response = TavilyClient(api_key=api_key).search(query=query, max_results=MAX_WEB_RESULTS)
    return response.get("results", [])
