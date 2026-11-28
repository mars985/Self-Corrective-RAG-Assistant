"""Unit tests for the routing policy and citation extraction."""

from __future__ import annotations

import pytest

from app.rag.nodes import decide_route, extract_citations
from app.rag.state import Chunk, initial_state


def state(retry_count=0, max_retries=2, web_used=False):
    base = initial_state("q", max_retries=max_retries)
    base["retry_count"] = retry_count
    base["web_search_used"] = web_used
    return base


# --- decide_route --------------------------------------------------------
def test_relevant_chunks_always_win(settings):
    decision, _ = decide_route(state(retry_count=2), 1, settings)
    assert decision == "generate"


def test_nothing_relevant_with_budget_left_rewrites(settings):
    decision, reason = decide_route(state(retry_count=0), 0, settings)
    assert decision == "rewrite"
    assert "1/2" in reason


def test_exhausted_budget_without_web_gives_up(settings):
    settings.enable_web_search = False
    decision, _ = decide_route(state(retry_count=2), 0, settings)
    assert decision == "no_answer"


def test_exhausted_budget_with_web_falls_back(settings):
    settings.enable_web_search = True
    settings.tavily_api_key = "test-key"
    decision, _ = decide_route(state(retry_count=2), 0, settings)
    assert decision == "web_search"


def test_web_search_is_not_attempted_twice(settings):
    settings.enable_web_search = True
    settings.tavily_api_key = "test-key"
    decision, _ = decide_route(state(retry_count=2, web_used=True), 0, settings)
    assert decision == "no_answer"


def test_web_search_without_a_key_is_not_offered(settings):
    """The flag alone must not route into a fallback that cannot run."""
    settings.enable_web_search = True
    settings.tavily_api_key = ""
    decision, _ = decide_route(state(retry_count=2), 0, settings)
    assert decision == "no_answer"


@pytest.mark.parametrize("used,budget,expected", [(0, 0, "no_answer"), (0, 1, "rewrite"), (1, 1, "no_answer")])
def test_boundary_conditions(settings, used, budget, expected):
    settings.enable_web_search = False
    decision, _ = decide_route(state(retry_count=used, max_retries=budget), 0, settings)
    assert decision == expected


# --- citation extraction -------------------------------------------------
def chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}",
        content=f"Doc {i} > Section\n\nbody text {i}",
        breadcrumb=f"Doc {i} > Section",
        doc_title=f"Doc {i}",
        source_file=f"doc{i}.md",
        section="Section",
    )


def test_only_cited_chunks_become_citations():
    chunks = [chunk(1), chunk(2), chunk(3)]
    citations = extract_citations("Answer [1] and also [3].", chunks)
    assert [c.marker for c in citations] == [1, 3]


def test_repeated_markers_are_deduplicated():
    citations = extract_citations("A [1] B [1] C [1]", [chunk(1)])
    assert len(citations) == 1


def test_out_of_range_markers_are_dropped():
    """A hallucinated marker must not be mapped onto an unrelated source."""
    citations = extract_citations("Claim [9] and [1].", [chunk(1)])
    assert [c.marker for c in citations] == [1]


def test_uncited_answer_yields_no_citations():
    assert extract_citations("No markers at all.", [chunk(1)]) == []


def test_snippet_strips_the_breadcrumb_prefix():
    citations = extract_citations("[1]", [chunk(1)])
    assert citations[0].snippet == "body text 1"
