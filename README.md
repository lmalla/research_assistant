# Research Assistant (LangGraph)

A small CLI research assistant built with LangGraph, written to learn
LangGraph's core concepts by building with them directly. Given a research
question, it searches the web, evaluates each source's trustworthiness,
extracts attributed facts, and writes a cited report to the terminal.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY
```

## Run

```bash
python main.py "what caused the 2008 financial crisis"
```

## Test

```bash
pytest
```

## What each file demonstrates

| File | LangGraph concept |
|---|---|
| `state.py` | Shared state as a `TypedDict` — the object every node reads/writes |
| `nodes.py` | Nodes as plain functions: `(state) -> partial_state_update` |
| `nodes.py::should_retry_search` | A routing function used with `add_conditional_edges` — note it can only choose the next node, never write state |
| `graph.py` | `StateGraph`, `add_node`, `add_edge`, `add_conditional_edges`, `.compile()` — the whole graph shape in one file |
| the retry loop (`search_web` <-> `evaluate_sources`) | A guarded cycle — the reason to reach for a graph library over a plain linear chain |
| `nodes.py` (Pydantic models) | Structured output (`with_structured_output`) — used in `evaluate_sources` and `extract_facts`; free-text generation in `generate_report` and query rephrase |
| `.env` (`LANGCHAIN_*` vars) | LangSmith tracing — optional, but the fastest way to *see* state flow through a running graph |

## Roadmap (not built yet, natural next steps)

1. **Fan-out with `Send`** — parallelize `evaluate_sources`/`extract_facts` per-source instead of one batched call each
2. **`fetch_content` node** — pull full page text instead of relying on search-result snippets
3. **Multi-query planner** — decompose the question into sub-questions before searching
4. **Human-in-the-loop** — `interrupt()` before `generate_report` to review facts before the report is written
5. **Persistence/checkpointing** — add a checkpointer so runs are resumable and state is inspectable after the fact
