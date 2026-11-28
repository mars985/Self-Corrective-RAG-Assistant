"""End-to-end workflow tests against stubs: state flow and bounded retries."""

from __future__ import annotations

import pytest

from app.rag.graph import build_graph
from app.rag.state import initial_state
from tests.stubs import StubVectorStore


async def run(graph, question="How do I validate a field before parsing?", **kwargs):
    return await graph.ainvoke(initial_state(question, **kwargs))


def nodes_visited(state) -> list[str]:
    return [step.node for step in state["trace"]]


# --- happy path ----------------------------------------------------------
async def test_relevant_documents_route_straight_to_generation(graph):
    state = await run(graph, max_retries=2)

    assert nodes_visited(state) == [
        "analyze_query",
        "retrieve",
        "grade_documents",
        "generate",
        "check_grounding",
    ]
    assert state["retry_count"] == 0
    assert state["answerable"] is True
    assert state["route"] == "accept"
    assert state["generation"]


async def test_answer_carries_resolved_citations(graph):
    state = await run(graph)

    assert len(state["citations"]) == 1
    citation = state["citations"][0]
    assert citation.marker == 1
    assert citation.source_file == "pydantic_validators.md"
    assert citation.url.startswith("https://docs.pydantic.dev")
    # The breadcrumb the chunker prepended must not leak into the snippet.
    assert not citation.snippet.startswith("Pydantic v2 - Validators >")


async def test_original_question_is_never_mutated(llm, store, settings):
    """The rewrite loop must not drift what the user actually asked."""
    llm.grade_rounds = [["irrelevant"], ["relevant"]]
    graph = build_graph(llm, store, settings)

    state = await run(graph, question="Original wording?", max_retries=2)

    assert state["question"] == "Original wording?"
    assert state["search_query"] != "Original wording?"


# --- the self-corrective retry loop --------------------------------------
async def test_irrelevant_then_relevant_triggers_exactly_one_rewrite(
    llm, store, settings
):
    llm.grade_rounds = [["irrelevant", "irrelevant"], ["relevant", "relevant"]]
    graph = build_graph(llm, store, settings)

    state = await run(graph, max_retries=2)

    assert nodes_visited(state).count("rewrite_query") == 1
    assert nodes_visited(state).count("retrieve") == 2
    assert state["retry_count"] == 1
    assert state["answerable"] is True
    assert len(state["grade_history"]) == 2
    assert state["grade_history"][0].kept == 0
    assert state["grade_history"][1].kept == 2


async def test_retry_ceiling_terminates_the_loop(llm, store, settings):
    """The loop must stop at max_retries, not spin until the recursion limit."""
    llm.default_grade = "irrelevant"
    graph = build_graph(llm, store, settings)

    state = await run(graph, max_retries=2)

    visited = nodes_visited(state)
    assert visited.count("rewrite_query") == 2      # exactly the budget
    assert visited.count("retrieve") == 3           # initial + 2 retries
    assert state["retry_count"] == 2
    assert state["route"] == "no_answer"
    assert state["answerable"] is False


async def test_max_retries_zero_disables_the_loop(llm, store, settings):
    llm.default_grade = "irrelevant"
    graph = build_graph(llm, store, settings)

    state = await run(graph, max_retries=0)

    assert "rewrite_query" not in nodes_visited(state)
    assert state["retry_count"] == 0
    assert state["answerable"] is False


@pytest.mark.parametrize("budget", [0, 1, 3])
async def test_rewrites_never_exceed_the_budget(llm, store, settings, budget):
    llm.default_grade = "irrelevant"
    graph = build_graph(llm, store, settings)

    state = await run(graph, max_retries=budget)

    assert nodes_visited(state).count("rewrite_query") == budget
    assert state["retry_count"] == budget


async def test_each_retry_uses_a_different_query(llm, store, settings):
    llm.default_grade = "irrelevant"
    graph = build_graph(llm, store, settings)

    state = await run(graph, max_retries=2)

    attempted = state["attempted_queries"]
    assert len(attempted) == 3
    assert len(set(attempted)) == 3, "a repeated query wastes the retry budget"


async def test_no_answer_explains_what_was_tried(llm, store, settings):
    llm.default_grade = "irrelevant"
    graph = build_graph(llm, store, settings)

    state = await run(graph, max_retries=1)

    answer = state["generation"]
    assert state["answerable"] is False
    assert state["citations"] == []
    assert "What I tried" in answer
    for query in state["attempted_queries"]:
        assert query in answer


# --- grading behaviour ---------------------------------------------------
async def test_irrelevant_chunks_are_filtered_out_of_generation(llm, store, settings):
    llm.grade_rounds = [["relevant", "irrelevant"]]
    graph = build_graph(llm, store, settings)

    state = await run(graph)

    assert len(state["documents"]) == 1
    assert state["documents"][0].chunk_id == "c1"
    assert state["grade_history"][0].kept == 1
    assert state["grade_history"][0].dropped == 1


async def test_grading_failure_fails_open(llm, store, settings):
    """A broken grader must not manufacture a false 'I don't know'."""
    llm.fail_on = {"Relevance"}
    graph = build_graph(llm, store, settings)

    state = await run(graph)

    assert state["answerable"] is True
    assert len(state["documents"]) == 2
    assert any("could not be graded" in w for w in state["warnings"])


async def test_empty_index_reaches_no_answer_without_crashing(llm, settings):
    graph = build_graph(llm, StubVectorStore(documents=[]), settings)

    state = await run(graph, max_retries=1)

    assert state["answerable"] is False
    assert any("empty" in w.lower() for w in state["warnings"])


# --- grounding / hallucination loop ------------------------------
async def test_ungrounded_answer_is_regenerated_once(llm, store, settings):
    llm.grounded_sequence = [False, True]
    graph = build_graph(llm, store, settings)

    state = await run(graph)

    visited = nodes_visited(state)
    assert visited.count("generate") == 2
    assert visited.count("check_grounding") == 2
    assert state["regenerated"] is True
    assert state["grounded"] is True


async def test_persistently_ungrounded_answer_is_capped_and_caveated(
    llm, store, settings
):
    llm.grounded_sequence = [False, False]
    graph = build_graph(llm, store, settings)

    state = await run(graph)

    # Bounded at one retry: the loop must not run until the recursion limit.
    assert nodes_visited(state).count("generate") == 2
    assert state["grounded"] is False
    assert "could not fully verify" in state["generation"]


async def test_grounding_check_can_be_disabled(llm, store, settings):
    settings.enable_grounding_check = False
    llm.grounded_sequence = [False, False]
    graph = build_graph(llm, store, settings)

    state = await run(graph)

    assert nodes_visited(state).count("generate") == 1
    assert state["grounded"] is None


# --- generation failure --------------------------------------------------
async def test_generation_failure_is_reported_not_fabricated(llm, store, settings):
    llm.fail_on = {"generate"}
    graph = build_graph(llm, store, settings)

    state = await run(graph)

    assert state["answerable"] is False
    assert "could not be generated" in state["generation"]
    assert state["citations"] == []


# --- query analysis ------------------------------------------------------
async def test_trace_records_timings_for_every_node(graph):
    state = await run(graph)

    assert len(state["trace"]) == 5
    for step in state["trace"]:
        assert step.node
        assert step.elapsed_ms >= 0
        assert step.decision
