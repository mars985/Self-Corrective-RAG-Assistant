# Self-Corrective RAG Assistant

A question-answering service over the Pydantic v2 docs, built with LangGraph and
FastAPI.

It's a RAG pipeline with a few extra checks. After retrieving chunks, an LLM
grades each one for relevance. If none are relevant, the query gets rewritten
and retried (up to 2 times), then it falls back to a web search, and if that
also fails it says it couldn't find an answer and lists the queries it tried.
After generating an answer, it checks the answer against the sources and
regenerates once if it finds unsupported claims.

Works with OpenAI or any OpenAI-compatible API, including Gemini's free tier.

**Stack:** Python, LangGraph, LangChain, FastAPI, ChromaDB, OpenAI/Gemini,
Tavily, SQLite, Streamlit, pytest

## How it works

```mermaid
graph TD
    START([question]) --> A[analyze_query]
    A --> R[retrieve]
    R --> G{grade_documents}
    G -->|some relevant| GEN[generate]
    G -->|none, retries left| RW[rewrite_query]
    G -->|none, out of retries| WS[web_search]
    G -->|none, no web search| NA[no_answer]
    RW --> R
    WS -->|found results| GEN
    WS -->|nothing| NA
    GEN --> CG{check_grounding}
    CG -->|ok| END([answer])
    CG -->|unsupported, first time| GEN
    NA --> END
```

The nodes are in [`app/rag/nodes.py`](app/rag/nodes.py):

- `analyze_query` rewrites the question into a search query and classifies it
  (conceptual, how-to, troubleshooting or API reference). It also resolves
  follow-up questions using the chat history.
- `retrieve` does a similarity search in Chroma (top 5 by default).
- `grade_documents` asks the LLM whether each chunk is relevant, one call per
  chunk, run concurrently. It drops the irrelevant ones and picks the next step.
- `rewrite_query` writes a different query, using the ones that already failed.
- `web_search` searches with Tavily, using the original question. Optional.
- `generate` writes the answer with `[n]` citations.
- `check_grounding` checks the answer against its sources.
- `no_answer` returns an "I don't know" with the queries it tried.

The graph always finishes: `retry_count` limits the rewrite loop and a
`regenerated` flag limits the grounding loop to one retry. Both are tested.

## Setup

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
cp .env.example .env
```

Put your API key in `.env` (see [Providers](#providers)), then build the index:

```bash
python -m scripts.ingest --reset
```

This chunks the five docs in `data/corpus/` (281 chunks) and embeds them. The
docs are already in the repo; `python -m scripts.fetch_corpus` re-downloads
them if you want a fresh copy.

Start the API:

```bash
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/docs> to try it.

There's also a small Streamlit UI. It calls the API, so keep uvicorn running and
start it in a second terminal:

```bash
streamlit run app/ui/streamlit_app.py
```

Along with each answer, the UI shows which path the graph took and which chunks
the grader rejected.

## Providers

`OPENAI_API_KEY` holds the key and `OPENAI_BASE_URL` picks the provider. Leave
the URL blank for OpenAI.

| Setting | OpenAI | Gemini (free tier) |
|---|---|---|
| `OPENAI_BASE_URL` | blank | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `LLM_MODEL` | `gpt-4o-mini` | `gemini-3.5-flash-lite` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | `gemini-embedding-001` |
| `STRUCTURED_OUTPUT_METHOD` | `json_schema` | `function_calling` |
| `MAX_CONCURRENT_LLM_CALLS` | `5` | `2` |
| `API_MAX_RETRIES` | `2` | `6` |
| `EMBEDDING_BATCH_SIZE` | `1000` | `50` |
| `EMBEDDING_TEXTS_PER_MINUTE` | `0` (no limit) | `90` |

`.env.example` has both versions. If you switch providers, re-run the ingest
with `--reset`, since embeddings from different models can't be mixed.

Indexing costs about half a cent on OpenAI and takes around 12 seconds. On
Gemini's free tier it's free but takes about 3 minutes, because the free tier
only allows 100 embeddings a minute.

`TAVILY_API_KEY` is optional. Without it, web search is skipped and the graph
goes straight to "I don't know".

## API

| Method | Endpoint | What it does |
|---|---|---|
| `POST` | `/query` | Ask a question |
| `POST` | `/ingest` | Add documents (file upload, URLs, or re-index the corpus) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{source_file}` | Remove a document |
| `POST` | `/feedback` | Thumbs up/down on an answer |
| `GET` | `/feedback`, `/feedback/stats` | Recent feedback and totals |
| `GET` | `/health` | Index size and which features are on |
| `GET` | `/graph` | The graph as a Mermaid diagram |
| `DELETE` | `/sessions/{id}` | Clear a conversation |

A query:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I run a validator before Pydantic parses a field?"}'
```

The response has the answer, the citations, every chunk the generator saw (with
its grade), and a `workflow` section showing what happened: which queries were
tried, how many chunks each grading round kept, whether web search was used, and
whether the grounding check passed. A shortened example:

```jsonc
{
  "answer": "Use `field_validator` with `mode='before'` ... [1]",
  "answerable": true,
  "citations": [
    { "marker": 1, "source_file": "pydantic_validators.md", "section": "Validators > Field validators" }
  ],
  "workflow": {
    "retries_used": 0,
    "route_decision": "accept",
    "grounded": true,
    "grading_rounds": [{ "attempt": 0, "retrieved": 5, "kept": 3, "dropped": 2 }]
  }
}
```

To see the retry loop, ask something the docs cover using different words
(e.g. "how do I make a field optional"). The first grading round keeps nothing,
the query is rewritten, and the second round finds it. Send `"max_retries": 0`
to turn retries off and compare.

For follow-up questions, send the same `session_id` with each request.

Errors come back as `{error, detail, hint}`. The main ones are `422` for bad
input, `503` when there's no API key or the index is empty, and `502` when the
model call fails.

## Chunking

The chunker ([`app/rag/chunking.py`](app/rag/chunking.py)) splits on markdown
headers first, then packs sections into chunks of up to 1000 characters with
150 characters of overlap between prose. Code blocks are never cut in half. If
one is too long, it's split on line boundaries and each piece gets its own code
fence.

Each chunk starts with its header path, like
`Pydantic v2 - Validators > Field validators`. That helps both the embedding and
the grader with short chunks, and the citations read better.

## Some design choices

- If the grading call fails, the chunk is kept. Dropping it would trigger a
  pointless rewrite and probably end in a wrong "I don't know". The query
  analysis, rewrite and grounding check also fall back to safe defaults.
  Generation doesn't, since a made-up answer is worse than an error. Every
  fallback is reported in `workflow.warnings`.
- Chunks are graded one per call instead of all five in one call, so each chunk
  is judged against the question rather than against the other chunks.
- Citations only include chunks the answer actually cites with `[n]`, not
  everything that was retrieved.
- Rewrites are tried before web search because they're cheaper and stay inside
  the docs.
- Retrieval is plain vector search, so rare exact names (like a config option
  mentioned once in the docs) can be missed. The query rewrite usually expands
  them into something that matches.
- Feedback goes to SQLite. Chat history lives in memory and keeps the last 10
  turns.

## Tests

```bash
pytest -q
```

71 tests, no API key or network needed. The graph takes the LLM and vector store
as arguments, so the tests pass in fakes from [`tests/stubs.py`](tests/stubs.py).
The fake LLM can be scripted to fail the first grading round and pass the second,
which is how the retry loop is tested.

The tests cover the routing logic, the retry and grounding limits, the
fallbacks, citation parsing, chunking (including code indentation), and every
API endpoint.

## Project layout

```
app/
  main.py, routes.py, schemas.py   FastAPI app and endpoints
  config.py                        settings from .env
  storage.py                       feedback (SQLite) and chat sessions
  rag/
    graph.py, nodes.py, state.py   the LangGraph workflow
    prompts.py                     prompts and their output schemas
    llm.py                         LLM client with fallbacks
    chunking.py, ingest.py         chunking and indexing
    store.py                       Chroma wrapper
  ui/streamlit_app.py              optional UI
data/corpus/                       the Pydantic docs used as the corpus
scripts/                           ingest and corpus download scripts
tests/
```

The files in `data/corpus/` come from the
[Pydantic docs](https://github.com/pydantic/pydantic) (MIT license).

## Limitations

- Built for a small set of docs. It hasn't been tried on a large corpus.
- Chat sessions are in memory, so they reset on restart and aren't shared
  between workers.
- Markdown, HTML and plain text only; no PDFs.
- No authentication.
- There's no labelled evaluation set, so "relevant" just means the grader said
  so.
