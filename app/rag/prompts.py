"""Prompts and the output schemas they go with."""

from typing import Literal

from pydantic import BaseModel, Field

from app.rag.state import ChatTurn, Chunk, QueryType

Message = tuple[str, str]


# --- query analysis ---
class Analysis(BaseModel):
    search_query: str = Field(description="Rewritten query, better for vector search.")
    query_type: Literal["conceptual", "how_to", "troubleshooting", "api_reference"]


ANALYSIS_SYSTEM = """\
You rewrite user questions so a vector search over technical documentation finds \
the right passages.

Rules:
- Keep exact technical identifiers (class names, decorators, parameters, error \
messages). Never simplify `model_validator` to "validator" -- exact symbols are \
the strongest retrieval signal there is.
- Expand vague wording into the terms the docs would use.
- If conversation history is given, resolve pronouns and references like "what \
about the other one?" into a standalone query that makes sense on its own.
- Do not answer the question.

Query types:
- conceptual: what something is, or why it works that way
- how_to: how to accomplish a task
- troubleshooting: an error, failure, or migration problem
- api_reference: a signature, parameter, or exact option name\
"""


def analysis_messages(question: str, history: list[ChatTurn] | None = None) -> list[Message]:
    parts = []
    if history:
        turns = "\n".join(f"{t.role}: {t.content}" for t in history[-6:])
        parts.append(f"Conversation so far:\n{turns}\n")
    parts.append(f"Current question: {question}")
    return [("system", ANALYSIS_SYSTEM), ("human", "\n".join(parts))]


# --- document grading ---
class Relevance(BaseModel):
    grade: Literal["relevant", "irrelevant"]
    reason: str = Field(default="", description="One short sentence.")


GRADING_SYSTEM = """\
Decide whether the passage helps answer the user's question.

'relevant' if it answers the question, partly answers it, or gives directly \
useful context (a code example, a parameter definition, a caveat about the exact \
feature asked about).

'irrelevant' if it only shares vocabulary with the question, is a table of \
contents or list of links, or covers a different feature that happens to use \
similar words.

Be strict but not perfectionist -- a partial answer counts as relevant.\
"""


def grading_messages(question: str, chunk: Chunk) -> list[Message]:
    return [
        ("system", GRADING_SYSTEM),
        (
            "human",
            f"Question:\n{question}\n\n"
            f"Passage (from {chunk.breadcrumb or chunk.source_file}):\n"
            f"---\n{chunk.content}\n---",
        ),
    ]


# --- query rewrite ---
class Rewrite(BaseModel):
    query: str = Field(description="A meaningfully different query, not a paraphrase.")


REWRITE_SYSTEM = """\
A vector search returned nothing relevant. Rewrite the query so it retrieves better.

Your rewrite must be meaningfully different from every attempt listed -- a \
synonym swap that returns the same chunks just wastes the retry budget.

Things to try:
- swap conceptual wording for the concrete API terms the docs use (or the reverse)
- broaden a too-specific query, or narrow a too-broad one
- use the library's own vocabulary rather than the user's

Output only the query. Do not answer the question.\
"""


def rewrite_messages(
    question: str, attempted: list[str], query_type: QueryType = "unknown"
) -> list[Message]:
    tried = "\n".join(f"- {q}" for q in attempted) or "- (none)"
    return [
        ("system", REWRITE_SYSTEM),
        (
            "human",
            f"Original question: {question}\nQuestion type: {query_type}\n\n"
            f"Already tried (all returned nothing relevant):\n{tried}",
        ),
    ]


# --- generation ---
GENERATION_SYSTEM = """\
Answer the question using only the numbered context passages provided.

Citations:
- Cite with bracketed markers matching the passage numbers: [1], [2].
- Put each citation right after the claim it supports, not all at the end.
- Only cite passages you actually used.

Grounding:
- Use only what the passages say. Do not add API details from memory, even if \
you're confident they're right -- an unsupported detail that happens to be true \
still teaches the user to trust ungrounded output.
- Never invent a code example. Only show code that appears in the passages. If \
the passages contain no code, don't write any -- say the docs here don't include \
an example instead.
- If a passage only mentions that something exists (a name in a list, say) \
without explaining it, report exactly that. Do not fill in the behaviour.
- If the passages only partly cover the question, answer that part and say \
plainly what's missing.
- If they don't answer it at all, say so. Do not improvise.

Style:
- Lead with the direct answer, then explain.
- Include a short code example when the passages have one.
- Match the depth of the question.\
"""

TYPE_HINTS = {
    "how_to": "The user wants steps. Give a concrete, ordered procedure.",
    "troubleshooting": "The user hit a problem. Lead with the cause, then the fix.",
    "api_reference": "The user wants exact names and signatures. Be precise and brief.",
    "conceptual": "The user wants understanding. Explain the mental model.",
}


def generation_messages(
    question: str,
    chunks: list[Chunk],
    query_type: QueryType = "unknown",
    history: list[ChatTurn] | None = None,
) -> list[Message]:
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        origin = "web result" if chunk.origin == "web" else "documentation"
        label = chunk.breadcrumb or chunk.doc_title or chunk.source_file
        blocks.append(f"[{i}] ({origin}) {label}\n{chunk.content}")
    context = "\n\n".join(blocks) if blocks else "(no context retrieved)"

    parts = []
    if history:
        turns = "\n".join(f"{t.role}: {t.content}" for t in history[-6:])
        parts.append(f"Conversation so far:\n{turns}\n")
    parts.append(f"Context passages:\n{context}\n")
    if hint := TYPE_HINTS.get(query_type):
        parts.append(f"Note: {hint}\n")
    parts.append(f"Question: {question}")

    return [("system", GENERATION_SYSTEM), ("human", "\n".join(parts))]


# --- grounding check ---
class Grounding(BaseModel):
    grounded: bool = Field(description="True if every substantive claim is supported.")
    unsupported_claims: list[str] = Field(default_factory=list)
    reason: str = Field(default="", description="One sentence.")


GROUNDING_SYSTEM = """\
Check a generated answer against the context it was supposed to use.

Mark grounded=false only if the answer contains one of these:
- a factual claim with no basis in the context -- an API name, parameter, \
behaviour, or version fact that simply isn't there
- a code example invented from nothing: the context contains no code, but the \
answer presents some anyway. Code is a claim, and a plausible-looking invented \
example is the most convincing way to be wrong.
- an explanation of what something does when the context only records that it \
exists -- for example, the context lists an option in a table of renames but \
never describes its behaviour, and the answer explains the behaviour anyway

Do NOT mark it ungrounded for any of these:
- rephrasing, summarising, or reorganising what the context says
- a code example adapted, shortened, or recombined from code in the context -- \
it does not have to match character for character
- ordinary connecting language, hedged statements, or citation markers
- saying that the context does not cover something. That is the honest outcome \
this system wants, not a failure.

You're checking faithfulness to the context, not correctness in general: an \
answer can be entirely true and still be ungrounded, which is how a confident \
wrong answer slips through.

When genuinely unsure, answer grounded=true. A false alarm here throws away a \
good answer and attaches a warning to it, which costs the user more than letting \
a borderline claim past.\
"""


def grounding_messages(question: str, answer: str, chunks: list[Chunk]) -> list[Message]:
    context = "\n\n".join(f"[{i}] {c.content}" for i, c in enumerate(chunks, 1)) or "(none)"
    return [
        ("system", GROUNDING_SYSTEM),
        ("human", f"Question:\n{question}\n\nContext:\n{context}\n\nAnswer to check:\n{answer}"),
    ]


REGENERATE_NOTE = """\

IMPORTANT: A previous attempt included claims the context does not support:
{claims}

Rewrite the answer using only what the context says. Where it's silent, say so.\
"""
