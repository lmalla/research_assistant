# Advanced Research Assistant (LangGraph) — Design

## Purpose

A small CLI research assistant, built with LangGraph, that takes a research
question, searches the web, evaluates the trustworthiness of what it finds,
extracts facts, and writes a cited report.

The functional goal is secondary to the real goal: **this project exists to
teach LangGraph from scratch, deeply enough to be valuable at work.** Every
design choice below favors legibility of LangGraph concepts (state, nodes,
edges, conditional routing, structured output) over feature completeness.
Where a more powerful approach was available but would have obscured the
underlying concept, the simpler approach was chosen deliberately, with the
more powerful version noted under Future Extensions.

## Architecture

```
START → search_web → evaluate_sources ─┬─(enough good sources)──→ extract_facts → generate_report → END
                ↑                       │
                └──(not enough, retry≤2)┘
```

A `StateGraph` with four nodes and one conditional edge (a guarded retry
loop). Every node is a function `(state) -> partial_state_update`; LangGraph
merges each node's return value into the shared state before the next node
runs. This is the central concept the project is built around.

- **search_web** — queries DuckDuckGo (free, no API key) for the current
  query, returns raw results (title/url/snippet)
- **evaluate_sources** — one Claude call, structured output, scores each
  source's trustworthiness 0–10 with a one-line reason
- *(routing)* **should_retry_search** — not a node; a plain function used
  with `add_conditional_edges` that decides whether to loop back to
  `search_web` or continue on to `extract_facts`
- **extract_facts** — one Claude call, structured output, pulls key facts
  (with source attribution + confidence) from sources that cleared the trust
  threshold
- **generate_report** — one Claude call that synthesizes the facts into a
  cited report, printed to the terminal

LangSmith tracing is wired in via environment variables. If
`LANGCHAIN_API_KEY` is set, every run produces a visual trace of state
flowing through each node in the LangSmith dashboard; if unset, the app
behaves identically without tracing. This is optional but recommended — it's
one of the fastest ways to build intuition for what a running graph is
actually doing.

## The Retry Loop

This is the one piece of real control flow in the graph, and it's the reason
a graph library is being used instead of a linear chain of function calls.

After `evaluate_sources`, `should_retry_search(state)` checks how many
sources scored `trust_score >= TRUST_THRESHOLD` (default 5):

- **≥ 2 good sources** → return `"continue"`, proceed to `extract_facts`
- **< 2 good sources and `retry_count < MAX_RETRIES` (default 2)** →
  increment `retry_count`, return `"retry"`, loop back to `search_web`
- **< 2 good sources and retries exhausted** → return `"continue"` anyway;
  the graph must always terminate, never loop forever, and a run with weak
  sources should still produce an (honest) report rather than get stuck

On a retry, `search_web` makes one small Claude call first — "the search for
`{original_query}` didn't turn up enough trustworthy sources; rephrase or
broaden it" — then searches again with the rephrased query. `original_query`
is kept in state, distinct from `query`, so each retry rephrases from the
user's actual question rather than compounding rephrasings.

## Shared State

A single `TypedDict` (the idiomatic LangGraph pattern) threading through
every node. No custom reducers are needed: nothing runs in parallel in this
design, so every field is a plain overwrite when a node returns it.

```python
class Source(TypedDict):
    title: str
    url: str
    snippet: str

class ScoredSource(Source):
    trust_score: int        # 0-10
    trust_reasoning: str     # Claude's one-line justification

class Fact(TypedDict):
    text: str
    source_url: str
    confidence: str          # "high" | "medium" | "low"

class ResearchState(TypedDict):
    query: str                          # current search query (may be rephrased on retry)
    original_query: str                 # the user's question, set once, never mutated
    retry_count: int                    # 0, 1, 2 — guards the loop
    sources: list[Source]               # written by search_web
    scored_sources: list[ScoredSource]  # written by evaluate_sources
    facts: list[Fact]                   # written by extract_facts
    report: str                         # written by generate_report
```

Each node returns only the keys it changes (e.g. `search_web` returns
`{"sources": [...], "query": ...}`); LangGraph handles merging that into the
running state.

## Node Behavior

**`search_web(state)`**
- `retry_count == 0`: search DuckDuckGo directly with `state["query"]`
  (top ~8 results)
- `retry_count > 0`: one Claude call to rephrase/broaden
  `state["original_query"]`, then search with that
- Returns `{"sources": [...], "query": <possibly rephrased>}`
- On search failure (rate limit, network error): caught, returns
  `{"sources": []}` for that attempt rather than raising — the retry loop
  naturally gives it another chance

**`evaluate_sources(state)`**
- One Claude call, `with_structured_output` + Pydantic model, given all of
  `state["sources"]` at once (title/url/snippet) → returns a trust score
  and one-line reasoning per source
- Returns `{"scored_sources": [...]}`
- On structured-output validation failure: caught and logged with what
  Claude actually returned, returns `{"scored_sources": []}` rather than
  crashing the run

**`should_retry_search(state)`** (routing function, not a node)
- Counts `scored_sources` with `trust_score >= TRUST_THRESHOLD`
- Returns `"retry"` or `"continue"` per the Retry Loop section above

**`extract_facts(state)`**
- Filters `scored_sources` to `trust_score >= TRUST_THRESHOLD`
- One Claude call, structured output, given those sources' snippets →
  returns a list of `Fact`s, each tagged with `source_url` and a confidence
  label
- If zero sources clear the bar even after retries, still calls Claude but
  explicitly instructs it to say so rather than fabricate facts
- Returns `{"facts": [...]}`

**`generate_report(state)`**
- One Claude call: given `original_query` + all `facts` (with
  attributions) → synthesizes a coherent, cited report (markdown-ish text:
  summary, key findings, sources list with trust scores)
- Returns `{"report": "..."}`
- `main.py` prints `state["report"]` to the terminal after `.invoke()`
  returns

All three Claude calls in `evaluate_sources`, `extract_facts`, and
`generate_report` (plus the small rephrasing call in `search_web`) use
**structured output** via Pydantic models where they return data to be
consumed by later nodes — arguably the single most work-relevant pattern in
this whole project, deliberately repeated in several slightly different
shapes so it becomes familiar rather than memorized once.

## Error Handling

- **Missing `ANTHROPIC_API_KEY`** — checked and fails fast with a clear
  message before the graph is even built
- **DuckDuckGo search fails/rate-limited** — caught in `search_web`, treated
  as zero results for that attempt, not a crash
- **Claude call fails (network/rate limit)** — relies on the Anthropic
  SDK's built-in retry; anything that still fails surfaces as a clear error
  rather than being silently swallowed
- **Structured output validation fails** — caught, logged with the raw
  response, node degrades to an empty result for that field
- **Zero trustworthy sources even after retries** — not an error condition;
  the graph completes normally and `generate_report` produces an honest
  "insufficient reliable sources found" report

## Project Structure

```
research_assistant/
├── main.py           # CLI entry point: argparse, build graph, .invoke(), print report
├── state.py           # ResearchState, Source, ScoredSource, Fact TypedDicts
├── nodes.py            # the 4 node functions + should_retry_search routing function
├── graph.py            # build_graph(): StateGraph wiring — add_node/add_edge/add_conditional_edges
├── prompts.py          # system/user prompt templates for each Claude call
├── search_tool.py     # DuckDuckGo search wrapper
├── config.py           # env var loading, constants (TRUST_THRESHOLD, MAX_RETRIES, MODEL_NAME)
├── requirements.txt
├── .env.example
├── tests/
└── README.md           # setup + which LangGraph concept each file demonstrates
```

`graph.py` is meant to be readable end to end as "the whole LangGraph
story" — every other file supports it, but that file is where the design
above should be visible at a glance.

## Tooling

- Python, `venv` + `pip` + `requirements.txt` — no additional package
  manager to learn, keeps focus on LangGraph itself
- Claude (Anthropic API) for all LLM calls
- DuckDuckGo search (`duckduckgo-search` / LangChain community tool) — free,
  no API key
- LangSmith tracing — optional, enabled via env vars

## Testing

- `should_retry_search` — pure function, unit tested directly against fake
  `ResearchState` values (this is where loop-logic bugs would actually hide)
- Filtering/formatting logic inside nodes (e.g. trust-threshold filtering in
  `extract_facts`) — unit tested with fake data, no API calls
- Node functions that call Claude — tested with the LLM call mocked,
  asserting the node reads/writes the correct state keys
- One manual end-to-end smoke test (`python main.py "<real question>"`) as
  the actual acceptance check; mocking the full graph adds little value here
- `pytest` + `unittest.mock`

## Out of Scope for v1 (Future Extensions)

Explicitly deferred, and worth listing in the README as a roadmap once v1
works:

1. **Fan-out with `Send`** — parallelize `evaluate_sources`/`extract_facts`
   per-source instead of one batched call each
2. **`fetch_content` node** — pull full page text instead of relying on
   search-result snippets
3. **Multi-query planner** — decompose the question into sub-questions
   before searching
4. **Human-in-the-loop** — `interrupt()` before `generate_report` to review
   facts before the report is written
5. **Persistence/checkpointing** — add a checkpointer so runs are resumable
   and state is inspectable after the fact
