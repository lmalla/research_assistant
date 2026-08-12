# Advanced Research Assistant (LangGraph) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI research assistant — `python main.py "question"` — as a LangGraph `StateGraph` with four nodes (search, evaluate trust, extract facts, generate report) and one guarded retry loop, structured so every core LangGraph concept (shared state, nodes, edges, conditional edges/cycles, structured output) is legible on its own.

**Architecture:**
```
START → search_web → evaluate_sources ─┬─(enough good sources)──→ extract_facts → generate_report → END
                ↑                       │
                └──(not enough, retry≤2)┘
```
A single `TypedDict` (`ResearchState`) threads through all four nodes. `should_retry_search` is a routing function (not a node) wired via `add_conditional_edges`. Because routing functions can only choose the next node — they cannot write state — `search_web` owns incrementing `retry_count` itself (see Task 5 for why).

**Tech Stack:** Python 3.11+, `venv` + `pip`, `langgraph`, `langchain-anthropic` (Claude), `duckduckgo-search` (free, no API key), `pydantic` (structured output), `python-dotenv`, `pytest` + `unittest.mock`. LangSmith tracing is optional, enabled purely via environment variables — no code changes required.

## Global Constraints

- `TRUST_THRESHOLD = 5` — minimum `trust_score` (0–10) for a source to be used
- `MIN_GOOD_SOURCES = 2` — minimum number of trustworthy sources before skipping retry
- `MAX_RETRIES = 2` — the loop makes at most 3 total search attempts (1 initial + 2 retries), then proceeds regardless
- `SEARCH_RESULT_COUNT = 8` — DuckDuckGo results requested per search
- Output is terminal-only (no files written) — spec explicitly deferred report persistence
- All Claude calls that return data consumed by later nodes use structured output via Pydantic models (`with_structured_output`), not free-text parsing
- No network calls (DuckDuckGo or Claude) in unit tests — everything is mocked except one manual end-to-end smoke test at the very end
- `ANTHROPIC_API_KEY` must be checked and fail fast with a clear message before the graph is built
- LangSmith env vars (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`) are documented but never required — the app must behave identically whether or not they're set

---

## Task 1: Project Scaffolding & Config

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `pytest.ini`
- Create: `config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `get_anthropic_api_key() -> str` (exits the process with a clear message if unset); constants `TRUST_THRESHOLD: int`, `MIN_GOOD_SOURCES: int`, `MAX_RETRIES: int`, `SEARCH_RESULT_COUNT: int`, `MODEL_NAME: str`. Every later task imports one or more of these from `config`.

- [ ] **Step 1: Create scaffolding files**

`requirements.txt`:
```
langgraph>=0.2.0
langchain-anthropic>=0.3.0
duckduckgo-search>=6.0.0
pydantic>=2.0.0
python-dotenv>=1.0.0
pytest>=8.0.0
```

`.env.example`:
```
# Required
ANTHROPIC_API_KEY=sk-ant-...

# Optional: overrides the default Claude model
# RESEARCH_ASSISTANT_MODEL=claude-sonnet-5

# Optional: enables LangSmith tracing (https://smith.langchain.com) so you
# can watch state flow through each node in a browser dashboard. The app
# runs identically with or without these set.
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=ls__...
# LANGCHAIN_PROJECT=research-assistant
```

`.gitignore`:
```
.venv/
__pycache__/
*.pyc
.env
.pytest_cache/
```

`pytest.ini`:
```
[pytest]
pythonpath = .
```

- [ ] **Step 2: Create venv and install dependencies**

Run:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Expected: dependencies install with no errors.

- [ ] **Step 3: Write the failing test**

`tests/test_config.py`:
```python
"""Tests for config.get_anthropic_api_key."""
import os
from unittest.mock import patch

import pytest

from config import get_anthropic_api_key


def test_get_anthropic_api_key_returns_key_when_set():
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test123"}):
        assert get_anthropic_api_key() == "sk-ant-test123"


def test_get_anthropic_api_key_exits_when_missing():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(SystemExit):
            get_anthropic_api_key()
```

- [ ] **Step 4: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 5: Implement config.py**

`config.py`:
```python
"""Environment configuration and constants for the research assistant."""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

TRUST_THRESHOLD = 5
MIN_GOOD_SOURCES = 2
MAX_RETRIES = 2
SEARCH_RESULT_COUNT = 8
MODEL_NAME = os.environ.get("RESEARCH_ASSISTANT_MODEL", "claude-sonnet-5")


def get_anthropic_api_key() -> str:
    """Return the Anthropic API key from the environment, or exit with a
    clear error message if it isn't set.
    """
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit(
            "ERROR: ANTHROPIC_API_KEY is not set.\n"
            "Set it in your environment or in a .env file, e.g.:\n"
            "  ANTHROPIC_API_KEY=sk-ant-...\n"
        )
    return key
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 7: Commit**

```bash
git add requirements.txt .env.example .gitignore pytest.ini config.py tests/test_config.py
git commit -m "Add project scaffolding and config module"
```

---

## Task 2: Shared State Schema

**Files:**
- Create: `state.py`
- Test: `tests/test_state.py`

**Interfaces:**
- Consumes: nothing (foundational module)
- Produces: `Source`, `ScoredSource`, `Fact`, `ResearchState` TypedDicts. Every later task imports its relevant type(s) from `state`.

- [ ] **Step 1: Write the failing test**

`tests/test_state.py`:
```python
"""Smoke tests confirming state.py's TypedDicts accept the expected shape."""
from state import Fact, ResearchState, ScoredSource, Source


def test_research_state_accepts_expected_shape():
    state: ResearchState = {
        "query": "q",
        "original_query": "q",
        "retry_count": 0,
        "sources": [{"title": "t", "url": "http://a.com", "snippet": "s"}],
        "scored_sources": [],
        "facts": [],
        "report": "",
    }
    assert state["query"] == "q"
    assert state["sources"][0]["url"] == "http://a.com"


def test_scored_source_extends_source_with_trust_fields():
    scored: ScoredSource = {
        "title": "t",
        "url": "http://a.com",
        "snippet": "s",
        "trust_score": 8,
        "trust_reasoning": "reputable outlet",
    }
    assert scored["trust_score"] == 8


def test_fact_shape():
    fact: Fact = {
        "text": "some fact",
        "source_url": "http://a.com",
        "confidence": "high",
    }
    assert fact["confidence"] == "high"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_state.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'state'`

- [ ] **Step 3: Implement state.py**

`state.py`:
```python
"""Shared state definitions for the research assistant graph.

ResearchState is the one object every node reads from and writes to. Each
node returns only the keys it changes; LangGraph merges that partial
update into the running state before the next node runs.
"""
from typing import TypedDict


class Source(TypedDict):
    title: str
    url: str
    snippet: str


class ScoredSource(Source):
    trust_score: int  # 0-10
    trust_reasoning: str


class Fact(TypedDict):
    text: str
    source_url: str
    confidence: str  # "high" | "medium" | "low"


class ResearchState(TypedDict):
    query: str  # current search query (may be rephrased on retry)
    original_query: str  # the user's question, set once, never mutated
    retry_count: int  # number of search attempts completed so far
    sources: list[Source]  # written by search_web
    scored_sources: list[ScoredSource]  # written by evaluate_sources
    facts: list[Fact]  # written by extract_facts
    report: str  # written by generate_report
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_state.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add state.py tests/test_state.py
git commit -m "Add shared ResearchState schema"
```

---

## Task 3: DuckDuckGo Search Tool

**Files:**
- Create: `search_tool.py`
- Test: `tests/test_search_tool.py`

**Interfaces:**
- Consumes: `Source` (TypedDict) from `state`
- Produces: `search_web_ddg(query: str, max_results: int = 8) -> list[Source]` — never raises; returns `[]` on any search failure. Used by `nodes.search_web` (Task 5).

- [ ] **Step 1: Write the failing test**

`tests/test_search_tool.py`:
```python
"""Tests for search_tool.search_web_ddg."""
from unittest.mock import MagicMock, patch

from search_tool import search_web_ddg


def test_search_web_ddg_normalizes_results():
    fake_ddgs_instance = MagicMock()
    fake_ddgs_instance.text.return_value = [
        {"title": "A", "href": "http://a.com", "body": "snippet a"},
        {"title": "B", "href": "http://b.com", "body": "snippet b"},
    ]
    fake_ddgs_instance.__enter__.return_value = fake_ddgs_instance
    fake_ddgs_instance.__exit__.return_value = False

    with patch("search_tool.DDGS", return_value=fake_ddgs_instance):
        results = search_web_ddg("test query", max_results=2)

    assert results == [
        {"title": "A", "url": "http://a.com", "snippet": "snippet a"},
        {"title": "B", "url": "http://b.com", "snippet": "snippet b"},
    ]
    fake_ddgs_instance.text.assert_called_once_with("test query", max_results=2)


def test_search_web_ddg_returns_empty_list_on_failure():
    with patch("search_tool.DDGS", side_effect=RuntimeError("boom")):
        results = search_web_ddg("test query")

    assert results == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_search_tool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'search_tool'`

- [ ] **Step 3: Implement search_tool.py**

`search_tool.py`:
```python
"""DuckDuckGo web search wrapper. Free, no API key required."""
from duckduckgo_search import DDGS

from state import Source


def search_web_ddg(query: str, max_results: int = 8) -> list[Source]:
    """Search DuckDuckGo and normalize results into Source dicts.

    Returns an empty list (rather than raising) if the search fails, so
    callers can treat "no results" and "search error" the same way.
    """
    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
    except Exception:
        return []

    sources: list[Source] = []
    for item in raw_results:
        sources.append(
            {
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", ""),
            }
        )
    return sources
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_search_tool.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add search_tool.py tests/test_search_tool.py
git commit -m "Add DuckDuckGo search tool wrapper"
```

---

## Task 4: Prompt Templates

**Files:**
- Create: `prompts.py`
- Test: `tests/test_prompts.py`

**Interfaces:**
- Consumes: `Source`, `ScoredSource`, `Fact` from `state`
- Produces: `rephrase_query_prompt(original_query: str) -> str`, `evaluate_sources_prompt(sources: list[Source]) -> str`, `extract_facts_prompt(query: str, sources: list[ScoredSource]) -> str`, `generate_report_prompt(query: str, facts: list[Fact]) -> str`. Used by `nodes.py` (Tasks 5, 6, 8, 9).

- [ ] **Step 1: Write the failing test**

`tests/test_prompts.py`:
```python
"""Tests for prompt template functions."""
from prompts import (
    evaluate_sources_prompt,
    extract_facts_prompt,
    generate_report_prompt,
    rephrase_query_prompt,
)


def test_rephrase_query_prompt_includes_original_query():
    prompt = rephrase_query_prompt("best electric cars 2026")
    assert "best electric cars 2026" in prompt


def test_evaluate_sources_prompt_lists_all_sources():
    sources = [
        {"title": "A", "url": "http://a.com", "snippet": "snip a"},
        {"title": "B", "url": "http://b.com", "snippet": "snip b"},
    ]
    prompt = evaluate_sources_prompt(sources)
    assert "http://a.com" in prompt
    assert "http://b.com" in prompt


def test_extract_facts_prompt_includes_query_and_sources():
    sources = [
        {
            "title": "A",
            "url": "http://a.com",
            "snippet": "snip a",
            "trust_score": 8,
            "trust_reasoning": "reliable",
        }
    ]
    prompt = extract_facts_prompt("my question", sources)
    assert "my question" in prompt
    assert "http://a.com" in prompt


def test_generate_report_prompt_handles_empty_facts():
    prompt = generate_report_prompt("my question", [])
    assert "no facts" in prompt.lower()


def test_generate_report_prompt_includes_facts():
    facts = [{"text": "Fact one", "source_url": "http://a.com", "confidence": "high"}]
    prompt = generate_report_prompt("my question", facts)
    assert "Fact one" in prompt
    assert "http://a.com" in prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prompts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prompts'`

- [ ] **Step 3: Implement prompts.py**

`prompts.py`:
```python
"""Prompt templates for each Claude call in the research assistant graph."""
from state import Fact, ScoredSource, Source


def rephrase_query_prompt(original_query: str) -> str:
    return (
        "A web search for the following research question did not turn up "
        f'enough trustworthy sources:\n\n"{original_query}"\n\n'
        "Rewrite it as a single broader or differently-phrased search query "
        "that is more likely to surface reliable results. "
        "Reply with only the rewritten query, no extra text."
    )


def evaluate_sources_prompt(sources: list[Source]) -> str:
    listed = "\n".join(
        f"{i}. title: {s['title']}\n   url: {s['url']}\n   snippet: {s['snippet']}"
        for i, s in enumerate(sources)
    )
    return (
        "Score the trustworthiness of each of the following web sources on "
        "a scale of 0-10, where 10 is a highly reliable source (e.g. "
        "government, academic, established news/reference outlets) and 0 is "
        "spam, SEO content farms, or unverifiable sources. Give a one-line "
        "reason for each score.\n\n"
        f"{listed}\n\n"
        "Return one entry per source, in the same order they were given."
    )


def extract_facts_prompt(query: str, sources: list[ScoredSource]) -> str:
    listed = "\n".join(f"- url: {s['url']}\n  snippet: {s['snippet']}" for s in sources)
    return (
        f'Research question: "{query}"\n\n'
        "Extract the key facts relevant to this question from the sources "
        "below. Each fact must be tagged with the exact source url it came "
        "from and a confidence level (high, medium, or low) based on how "
        "directly the snippet supports it. If the sources do not contain "
        "enough information to answer the question, return an empty list "
        "rather than inventing facts.\n\n"
        f"{listed}"
    )


def generate_report_prompt(query: str, facts: list[Fact]) -> str:
    if not facts:
        listed = "(no facts were extracted from trustworthy sources)"
    else:
        listed = "\n".join(
            f"- {f['text']} (source: {f['source_url']}, confidence: {f['confidence']})"
            for f in facts
        )
    return (
        f'Research question: "{query}"\n\n'
        "Using only the facts below, write a concise, well-organized report "
        "that answers the question. Include a short summary, a key findings "
        "section citing sources inline, and end with a References section "
        "listing each source url. If there are no facts, say plainly that "
        "insufficient reliable sources were found rather than guessing.\n\n"
        f"Facts:\n{listed}"
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prompts.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add prompts.py tests/test_prompts.py
git commit -m "Add prompt templates for research assistant Claude calls"
```

---

## Task 5: Node — search_web

**Files:**
- Create: `nodes.py`
- Test: `tests/test_nodes_search_web.py`

**Interfaces:**
- Consumes: `search_web_ddg` from `search_tool`; `rephrase_query_prompt` from `prompts`; `MODEL_NAME` from `config`; `ResearchState` from `state`
- Produces: `_llm() -> ChatAnthropic` (private helper, reused by every later node task); `search_web(state: ResearchState) -> dict` returning `{"sources": list[Source], "query": str, "retry_count": int}`. Used by `graph.py` (Task 10).

This is the trickiest node conceptually: **`add_conditional_edges` routing functions can only pick the next node — they cannot write state.** Since the retry loop needs a counter, `search_web` (a real node, which *can* write state) owns incrementing `retry_count` every time it runs. `retry_count` means "number of search attempts completed so far": 0 before the first attempt, 1 after the first, etc. `search_web` reads it (before incrementing) to decide whether to rephrase the query, then always returns it incremented by 1.

- [ ] **Step 1: Write the failing test**

`tests/test_nodes_search_web.py`:
```python
"""Tests for nodes.search_web."""
from unittest.mock import MagicMock, patch

from config import SEARCH_RESULT_COUNT
from nodes import search_web


def _state(retry_count=0, query="original question"):
    return {
        "query": query,
        "original_query": "original question",
        "retry_count": retry_count,
        "sources": [],
        "scored_sources": [],
        "facts": [],
        "report": "",
    }


def test_search_web_searches_directly_on_first_attempt():
    fake_sources = [{"title": "A", "url": "http://a.com", "snippet": "s"}]
    with patch("nodes.search_web_ddg", return_value=fake_sources) as mock_search:
        result = search_web(_state(retry_count=0))

    mock_search.assert_called_once_with("original question", max_results=SEARCH_RESULT_COUNT)
    assert result == {
        "sources": fake_sources,
        "query": "original question",
        "retry_count": 1,
    }


def test_search_web_rephrases_query_on_retry():
    fake_response = MagicMock()
    fake_response.content = "broader rephrased query"
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = fake_response

    with patch("nodes._llm", return_value=fake_llm), patch(
        "nodes.search_web_ddg", return_value=[]
    ) as mock_search:
        result = search_web(_state(retry_count=1))

    fake_llm.invoke.assert_called_once()
    mock_search.assert_called_once_with("broader rephrased query", max_results=SEARCH_RESULT_COUNT)
    assert result == {"sources": [], "query": "broader rephrased query", "retry_count": 2}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_nodes_search_web.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'nodes'`

- [ ] **Step 3: Implement nodes.py**

`nodes.py`:
```python
"""LangGraph node functions for the research assistant."""
from langchain_anthropic import ChatAnthropic

from config import MODEL_NAME, SEARCH_RESULT_COUNT
from prompts import rephrase_query_prompt
from search_tool import search_web_ddg
from state import ResearchState


def _llm() -> ChatAnthropic:
    """Build a fresh Claude client. Called per-invocation (not cached at
    module scope) so tests can patch it cleanly for each node.
    """
    return ChatAnthropic(model=MODEL_NAME, temperature=0)


def search_web(state: ResearchState) -> dict:
    """Search the web for the current query.

    retry_count reflects how many search attempts have completed so far
    (0 before the first attempt). On any attempt after the first, the
    original question is rephrased via Claude before searching again —
    this is why the increment happens here rather than in the routing
    function: add_conditional_edges routing functions can only choose the
    next node, they cannot write state, so any state change the loop
    needs must happen in a node.
    """
    attempts_so_far = state["retry_count"]

    if attempts_so_far == 0:
        query = state["query"]
    else:
        prompt = rephrase_query_prompt(state["original_query"])
        response = _llm().invoke(prompt)
        query = response.content.strip()

    sources = search_web_ddg(query, max_results=SEARCH_RESULT_COUNT)
    return {"sources": sources, "query": query, "retry_count": attempts_so_far + 1}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_nodes_search_web.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add nodes.py tests/test_nodes_search_web.py
git commit -m "Add search_web node"
```

---

## Task 6: Node — evaluate_sources

**Files:**
- Modify: `nodes.py`
- Test: `tests/test_nodes_evaluate_sources.py`

**Interfaces:**
- Consumes: `_llm()` (Task 5); `evaluate_sources_prompt` from `prompts`; `ScoredSource` from `state`
- Produces: `evaluate_sources(state: ResearchState) -> dict` returning `{"scored_sources": list[ScoredSource]}`. Used by `graph.py` (Task 10) and read by `should_retry_search` (Task 7) and `extract_facts` (Task 8).

- [ ] **Step 1: Write the failing test**

`tests/test_nodes_evaluate_sources.py`:
```python
"""Tests for nodes.evaluate_sources."""
from unittest.mock import MagicMock, patch

from nodes import evaluate_sources


def _state_with_sources(sources):
    return {
        "query": "q",
        "original_query": "q",
        "retry_count": 0,
        "sources": sources,
        "scored_sources": [],
        "facts": [],
        "report": "",
    }


def test_evaluate_sources_scores_each_source():
    sources = [
        {"title": "A", "url": "http://a.com", "snippet": "snip a"},
        {"title": "B", "url": "http://b.com", "snippet": "snip b"},
    ]

    fake_result = MagicMock()
    fake_result.scores = [
        MagicMock(trust_score=9, trust_reasoning="reliable outlet"),
        MagicMock(trust_score=2, trust_reasoning="unverified blog"),
    ]
    fake_structured_llm = MagicMock()
    fake_structured_llm.invoke.return_value = fake_result
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured_llm

    with patch("nodes._llm", return_value=fake_llm):
        result = evaluate_sources(_state_with_sources(sources))

    assert result == {
        "scored_sources": [
            {
                "title": "A",
                "url": "http://a.com",
                "snippet": "snip a",
                "trust_score": 9,
                "trust_reasoning": "reliable outlet",
            },
            {
                "title": "B",
                "url": "http://b.com",
                "snippet": "snip b",
                "trust_score": 2,
                "trust_reasoning": "unverified blog",
            },
        ]
    }


def test_evaluate_sources_returns_empty_list_when_no_sources():
    result = evaluate_sources(_state_with_sources([]))
    assert result == {"scored_sources": []}


def test_evaluate_sources_handles_llm_failure_gracefully():
    fake_llm = MagicMock()
    fake_llm.with_structured_output.side_effect = RuntimeError("boom")

    with patch("nodes._llm", return_value=fake_llm):
        result = evaluate_sources(
            _state_with_sources([{"title": "A", "url": "http://a.com", "snippet": "s"}])
        )

    assert result == {"scored_sources": []}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_nodes_evaluate_sources.py -v`
Expected: FAIL with `ImportError: cannot import name 'evaluate_sources' from 'nodes'`

- [ ] **Step 3: Add evaluate_sources to nodes.py**

Replace the full contents of `nodes.py` with:
```python
"""LangGraph node functions for the research assistant."""
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

from config import MODEL_NAME, SEARCH_RESULT_COUNT
from prompts import evaluate_sources_prompt, rephrase_query_prompt
from search_tool import search_web_ddg
from state import ResearchState, ScoredSource


def _llm() -> ChatAnthropic:
    """Build a fresh Claude client. Called per-invocation (not cached at
    module scope) so tests can patch it cleanly for each node.
    """
    return ChatAnthropic(model=MODEL_NAME, temperature=0)


class _TrustScore(BaseModel):
    trust_score: int = Field(ge=0, le=10)
    trust_reasoning: str


class _TrustScores(BaseModel):
    scores: list[_TrustScore]


def search_web(state: ResearchState) -> dict:
    """Search the web for the current query.

    retry_count reflects how many search attempts have completed so far
    (0 before the first attempt). On any attempt after the first, the
    original question is rephrased via Claude before searching again —
    this is why the increment happens here rather than in the routing
    function: add_conditional_edges routing functions can only choose the
    next node, they cannot write state, so any state change the loop
    needs must happen in a node.
    """
    attempts_so_far = state["retry_count"]

    if attempts_so_far == 0:
        query = state["query"]
    else:
        prompt = rephrase_query_prompt(state["original_query"])
        response = _llm().invoke(prompt)
        query = response.content.strip()

    sources = search_web_ddg(query, max_results=SEARCH_RESULT_COUNT)
    return {"sources": sources, "query": query, "retry_count": attempts_so_far + 1}


def evaluate_sources(state: ResearchState) -> dict:
    """Score each found source's trustworthiness with Claude."""
    sources = state["sources"]
    if not sources:
        return {"scored_sources": []}

    try:
        structured_llm = _llm().with_structured_output(_TrustScores)
        result = structured_llm.invoke(evaluate_sources_prompt(sources))
        scores = result.scores
    except Exception:
        return {"scored_sources": []}

    scored_sources: list[ScoredSource] = []
    for source, score in zip(sources, scores):
        scored_sources.append(
            {
                **source,
                "trust_score": score.trust_score,
                "trust_reasoning": score.trust_reasoning,
            }
        )
    return {"scored_sources": scored_sources}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_nodes_search_web.py tests/test_nodes_evaluate_sources.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add nodes.py tests/test_nodes_evaluate_sources.py
git commit -m "Add evaluate_sources node"
```

---

## Task 7: Routing Function — should_retry_search

**Files:**
- Modify: `nodes.py`
- Test: `tests/test_nodes_should_retry_search.py`

**Interfaces:**
- Consumes: `TRUST_THRESHOLD`, `MIN_GOOD_SOURCES`, `MAX_RETRIES` from `config`
- Produces: `should_retry_search(state: ResearchState) -> Literal["retry", "continue"]`. Wired into `graph.py` (Task 10) via `add_conditional_edges`, mapping `"retry"` back to `search_web` and `"continue"` to `extract_facts`.

This is the routing function guarding the loop — the one place a bug would cause an infinite loop or a premature stop, so it gets pure, direct unit tests with no mocking at all.

- [ ] **Step 1: Write the failing test**

`tests/test_nodes_should_retry_search.py`:
```python
"""Tests for nodes.should_retry_search — the routing function guarding the
retry loop. Pure function, no mocking needed.
"""
from config import MAX_RETRIES
from nodes import should_retry_search


def _scored(trust_score):
    return {"title": "t", "url": "u", "snippet": "s", "trust_score": trust_score, "trust_reasoning": "r"}


def _state(scored_sources, retry_count):
    return {
        "query": "q",
        "original_query": "q",
        "retry_count": retry_count,
        "sources": [],
        "scored_sources": scored_sources,
        "facts": [],
        "report": "",
    }


def test_continues_when_enough_good_sources_found():
    state = _state([_scored(9), _scored(8)], retry_count=1)
    assert should_retry_search(state) == "continue"


def test_retries_when_too_few_good_sources_and_retries_remain():
    state = _state([_scored(2)], retry_count=1)
    assert should_retry_search(state) == "retry"


def test_stops_retrying_once_max_retries_reached():
    state = _state([_scored(2)], retry_count=MAX_RETRIES + 1)
    assert should_retry_search(state) == "continue"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_nodes_should_retry_search.py -v`
Expected: FAIL with `ImportError: cannot import name 'should_retry_search' from 'nodes'`

- [ ] **Step 3: Add should_retry_search to nodes.py**

Append to the end of `nodes.py` (after `evaluate_sources`), and add `Literal` to the `typing` import and `MAX_RETRIES`, `MIN_GOOD_SOURCES`, `TRUST_THRESHOLD` to the `config` import at the top of the file:

Replace this line:
```python
from config import MODEL_NAME, SEARCH_RESULT_COUNT
```
with:
```python
from typing import Literal

from config import MAX_RETRIES, MIN_GOOD_SOURCES, MODEL_NAME, SEARCH_RESULT_COUNT, TRUST_THRESHOLD
```

Then append this function at the end of the file:
```python
def should_retry_search(state: ResearchState) -> Literal["retry", "continue"]:
    """Routing function for add_conditional_edges: decide whether to loop
    back to search_web or continue on to extract_facts. Not a node — it
    only returns the name of the next node, it does not update state.
    """
    good_sources = [
        s for s in state["scored_sources"] if s["trust_score"] >= TRUST_THRESHOLD
    ]
    if len(good_sources) < MIN_GOOD_SOURCES and state["retry_count"] <= MAX_RETRIES:
        return "retry"
    return "continue"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_nodes_search_web.py tests/test_nodes_evaluate_sources.py tests/test_nodes_should_retry_search.py -v`
Expected: PASS (8 passed)

- [ ] **Step 5: Commit**

```bash
git add nodes.py tests/test_nodes_should_retry_search.py
git commit -m "Add should_retry_search routing function"
```

---

## Task 8: Node — extract_facts

**Files:**
- Modify: `nodes.py`
- Test: `tests/test_nodes_extract_facts.py`

**Interfaces:**
- Consumes: `_llm()` (Task 5); `extract_facts_prompt` from `prompts`; `TRUST_THRESHOLD` from `config`; `Fact` from `state`
- Produces: `extract_facts(state: ResearchState) -> dict` returning `{"facts": list[Fact]}`. Used by `graph.py` (Task 10).

- [ ] **Step 1: Write the failing test**

`tests/test_nodes_extract_facts.py`:
```python
"""Tests for nodes.extract_facts."""
from unittest.mock import MagicMock, patch

from nodes import extract_facts


def _state(scored_sources):
    return {
        "query": "q",
        "original_query": "what caused the event",
        "retry_count": 0,
        "sources": [],
        "scored_sources": scored_sources,
        "facts": [],
        "report": "",
    }


def test_extract_facts_only_uses_sources_above_trust_threshold():
    scored_sources = [
        {"title": "A", "url": "http://a.com", "snippet": "reliable info", "trust_score": 8, "trust_reasoning": "r"},
        {"title": "B", "url": "http://b.com", "snippet": "sketchy info", "trust_score": 2, "trust_reasoning": "r"},
    ]

    fake_fact = MagicMock(text="fact one", source_url="http://a.com", confidence="high")
    fake_result = MagicMock(facts=[fake_fact])
    fake_structured_llm = MagicMock()
    fake_structured_llm.invoke.return_value = fake_result
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured_llm

    with patch("nodes._llm", return_value=fake_llm):
        result = extract_facts(_state(scored_sources))

    prompt_used = fake_structured_llm.invoke.call_args[0][0]
    assert "reliable info" in prompt_used
    assert "sketchy info" not in prompt_used

    assert result == {"facts": [{"text": "fact one", "source_url": "http://a.com", "confidence": "high"}]}


def test_extract_facts_handles_llm_failure_gracefully():
    fake_llm = MagicMock()
    fake_llm.with_structured_output.side_effect = RuntimeError("boom")

    with patch("nodes._llm", return_value=fake_llm):
        result = extract_facts(
            _state([{"title": "A", "url": "http://a.com", "snippet": "s", "trust_score": 8, "trust_reasoning": "r"}])
        )

    assert result == {"facts": []}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_nodes_extract_facts.py -v`
Expected: FAIL with `ImportError: cannot import name 'extract_facts' from 'nodes'`

- [ ] **Step 3: Add extract_facts to nodes.py**

Replace this line at the top of `nodes.py`:
```python
from prompts import evaluate_sources_prompt, rephrase_query_prompt
```
with:
```python
from prompts import evaluate_sources_prompt, extract_facts_prompt, rephrase_query_prompt
```

Replace this line:
```python
from state import ResearchState, ScoredSource
```
with:
```python
from state import Fact, ResearchState, ScoredSource
```

Add this class near the other Pydantic models (after `_TrustScores`):
```python
class _ExtractedFact(BaseModel):
    text: str
    source_url: str
    confidence: Literal["high", "medium", "low"]


class _ExtractedFacts(BaseModel):
    facts: list[_ExtractedFact]
```

Append this function at the end of the file:
```python
def extract_facts(state: ResearchState) -> dict:
    """Extract attributed facts from sources that cleared the trust threshold."""
    good_sources = [
        s for s in state["scored_sources"] if s["trust_score"] >= TRUST_THRESHOLD
    ]

    try:
        structured_llm = _llm().with_structured_output(_ExtractedFacts)
        result = structured_llm.invoke(
            extract_facts_prompt(state["original_query"], good_sources)
        )
        extracted = result.facts
    except Exception:
        return {"facts": []}

    facts: list[Fact] = [
        {"text": f.text, "source_url": f.source_url, "confidence": f.confidence}
        for f in extracted
    ]
    return {"facts": facts}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/ -v`
Expected: PASS (all tests so far, 15 passed)

- [ ] **Step 5: Commit**

```bash
git add nodes.py tests/test_nodes_extract_facts.py
git commit -m "Add extract_facts node"
```

---

## Task 9: Node — generate_report

**Files:**
- Modify: `nodes.py`
- Test: `tests/test_nodes_generate_report.py`

**Interfaces:**
- Consumes: `_llm()` (Task 5); `generate_report_prompt` from `prompts`
- Produces: `generate_report(state: ResearchState) -> dict` returning `{"report": str}`. Used by `graph.py` (Task 10) and printed by `main.py` (Task 11).

- [ ] **Step 1: Write the failing test**

`tests/test_nodes_generate_report.py`:
```python
"""Tests for nodes.generate_report."""
from unittest.mock import MagicMock, patch

from nodes import generate_report


def _state(facts):
    return {
        "query": "q",
        "original_query": "what caused the event",
        "retry_count": 0,
        "sources": [],
        "scored_sources": [],
        "facts": facts,
        "report": "",
    }


def test_generate_report_returns_llm_output():
    fake_response = MagicMock()
    fake_response.content = "# Report\n\nFinal answer with citations."
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = fake_response

    facts = [{"text": "fact one", "source_url": "http://a.com", "confidence": "high"}]

    with patch("nodes._llm", return_value=fake_llm):
        result = generate_report(_state(facts))

    prompt_used = fake_llm.invoke.call_args[0][0]
    assert "fact one" in prompt_used
    assert "what caused the event" in prompt_used
    assert result == {"report": "# Report\n\nFinal answer with citations."}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_nodes_generate_report.py -v`
Expected: FAIL with `ImportError: cannot import name 'generate_report' from 'nodes'`

- [ ] **Step 3: Add generate_report to nodes.py**

Replace this line at the top of `nodes.py`:
```python
from prompts import evaluate_sources_prompt, extract_facts_prompt, rephrase_query_prompt
```
with:
```python
from prompts import (
    evaluate_sources_prompt,
    extract_facts_prompt,
    generate_report_prompt,
    rephrase_query_prompt,
)
```

Append this function at the end of the file:
```python
def generate_report(state: ResearchState) -> dict:
    """Synthesize the extracted facts into a final cited report."""
    prompt = generate_report_prompt(state["original_query"], state["facts"])
    response = _llm().invoke(prompt)
    return {"report": response.content}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/ -v`
Expected: PASS (all tests so far, 16 passed)

- [ ] **Step 5: Commit**

```bash
git add nodes.py tests/test_nodes_generate_report.py
git commit -m "Add generate_report node"
```

---

## Task 10: Graph Wiring

**Files:**
- Create: `graph.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `search_web`, `evaluate_sources`, `should_retry_search`, `extract_facts`, `generate_report` from `nodes`; `ResearchState` from `state`
- Produces: `build_graph() -> CompiledStateGraph` with a `.invoke(state: dict) -> dict` method. Used by `main.py` (Task 11).

This is the file that shows the whole graph shape at a glance — every other file supports it. These tests verify the wiring itself (linear path and the retry loop), not any individual node's LLM logic, so all four node functions are replaced with simple fakes.

- [ ] **Step 1: Write the failing test**

`tests/test_graph.py`:
```python
"""Integration tests for the compiled graph: verifies node wiring and the
retry loop terminate correctly. Node functions are faked; should_retry_search
is the real routing function from nodes.py so the loop logic itself is
exercised end to end.
"""
from unittest.mock import patch

from config import MAX_RETRIES
from graph import build_graph


def _initial_state(query="test question"):
    return {
        "query": query,
        "original_query": query,
        "retry_count": 0,
        "sources": [],
        "scored_sources": [],
        "facts": [],
        "report": "",
    }


def test_graph_runs_linear_path_when_enough_good_sources_found():
    call_counts = {"search_web": 0, "evaluate_sources": 0, "extract_facts": 0, "generate_report": 0}

    def fake_search_web(state):
        call_counts["search_web"] += 1
        return {
            "sources": [{"title": "A", "url": "http://a.com", "snippet": "s"}],
            "retry_count": state["retry_count"] + 1,
        }

    def fake_evaluate_sources(state):
        call_counts["evaluate_sources"] += 1
        return {
            "scored_sources": [
                {"title": "A", "url": "http://a.com", "snippet": "s", "trust_score": 9, "trust_reasoning": "reliable"},
                {"title": "B", "url": "http://b.com", "snippet": "s", "trust_score": 9, "trust_reasoning": "reliable"},
            ]
        }

    def fake_extract_facts(state):
        call_counts["extract_facts"] += 1
        return {"facts": [{"text": "fact", "source_url": "http://a.com", "confidence": "high"}]}

    def fake_generate_report(state):
        call_counts["generate_report"] += 1
        return {"report": "final report"}

    with patch("graph.search_web", fake_search_web), patch(
        "graph.evaluate_sources", fake_evaluate_sources
    ), patch("graph.extract_facts", fake_extract_facts), patch(
        "graph.generate_report", fake_generate_report
    ):
        app = build_graph()
        final_state = app.invoke(_initial_state())

    assert call_counts == {"search_web": 1, "evaluate_sources": 1, "extract_facts": 1, "generate_report": 1}
    assert final_state["report"] == "final report"


def test_graph_retries_up_to_max_when_sources_are_never_good_enough():
    call_counts = {"search_web": 0}

    def fake_search_web(state):
        call_counts["search_web"] += 1
        return {"sources": [], "retry_count": state["retry_count"] + 1}

    def fake_evaluate_sources(state):
        return {"scored_sources": []}  # never enough good sources

    def fake_extract_facts(state):
        return {"facts": []}

    def fake_generate_report(state):
        return {"report": "insufficient sources report"}

    with patch("graph.search_web", fake_search_web), patch(
        "graph.evaluate_sources", fake_evaluate_sources
    ), patch("graph.extract_facts", fake_extract_facts), patch(
        "graph.generate_report", fake_generate_report
    ):
        app = build_graph()
        final_state = app.invoke(_initial_state())

    assert call_counts["search_web"] == MAX_RETRIES + 1  # 1 initial attempt + MAX_RETRIES retries
    assert final_state["report"] == "insufficient sources report"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_graph.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'graph'`

- [ ] **Step 3: Implement graph.py**

`graph.py`:
```python
"""Wires the ResearchState nodes into a LangGraph StateGraph.

This is the file to read to see the whole graph shape at a glance:

    START -> search_web -> evaluate_sources --(enough sources)--> extract_facts -> generate_report -> END
                    ^                        |
                    +----(not enough, retry)-+
"""
from langgraph.graph import END, START, StateGraph

from nodes import (
    evaluate_sources,
    extract_facts,
    generate_report,
    search_web,
    should_retry_search,
)
from state import ResearchState


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("search_web", search_web)
    graph.add_node("evaluate_sources", evaluate_sources)
    graph.add_node("extract_facts", extract_facts)
    graph.add_node("generate_report", generate_report)

    graph.add_edge(START, "search_web")
    graph.add_edge("search_web", "evaluate_sources")
    graph.add_conditional_edges(
        "evaluate_sources",
        should_retry_search,
        {"retry": "search_web", "continue": "extract_facts"},
    )
    graph.add_edge("extract_facts", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_graph.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add graph.py tests/test_graph.py
git commit -m "Wire nodes into the LangGraph StateGraph"
```

---

## Task 11: CLI Entry Point

**Files:**
- Create: `main.py`
- Test: `tests/test_main.py`

**Interfaces:**
- Consumes: `get_anthropic_api_key` from `config`; `build_graph` from `graph`
- Produces: `main() -> None` — parses `sys.argv`, builds the initial `ResearchState`, invokes the graph, prints `final_state["report"]`. This is the program's entry point (`if __name__ == "__main__"`).

- [ ] **Step 1: Write the failing test**

`tests/test_main.py`:
```python
"""Tests for main.py's CLI entry point."""
import sys
from unittest.mock import MagicMock, patch

import main


def test_main_invokes_graph_with_initial_state_and_prints_report(capsys):
    fake_app = MagicMock()
    fake_app.invoke.return_value = {"report": "final report text"}

    with patch("main.get_anthropic_api_key"), patch(
        "main.build_graph", return_value=fake_app
    ), patch.object(sys, "argv", ["main.py", "what is langgraph"]):
        main.main()

    fake_app.invoke.assert_called_once_with(
        {
            "query": "what is langgraph",
            "original_query": "what is langgraph",
            "retry_count": 0,
            "sources": [],
            "scored_sources": [],
            "facts": [],
            "report": "",
        }
    )
    captured = capsys.readouterr()
    assert "final report text" in captured.out


def test_main_checks_for_api_key_before_building_graph():
    with patch("main.get_anthropic_api_key") as mock_check, patch(
        "main.build_graph"
    ) as mock_build, patch.object(sys, "argv", ["main.py", "q"]):
        mock_build.return_value.invoke.return_value = {"report": "r"}
        main.main()

    mock_check.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 3: Implement main.py**

`main.py`:
```python
"""CLI entry point for the research assistant.

Usage: python main.py "your research question"
"""
import argparse

from config import get_anthropic_api_key
from graph import build_graph


def main() -> None:
    get_anthropic_api_key()  # fail fast if not set

    parser = argparse.ArgumentParser(
        description=(
            "Research a question by searching the web, evaluating source "
            "trustworthiness, extracting facts, and generating a cited report."
        )
    )
    parser.add_argument("question", help="The research question to investigate")
    args = parser.parse_args()

    app = build_graph()
    initial_state = {
        "query": args.question,
        "original_query": args.question,
        "retry_count": 0,
        "sources": [],
        "scored_sources": [],
        "facts": [],
        "report": "",
    }
    final_state = app.invoke(initial_state)

    print(final_state["report"])


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_main.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "Add CLI entry point"
```

---

## Task 12: README & Manual Smoke Test

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: nothing (documentation only)
- Produces: nothing consumed by other tasks — this is the final task

- [ ] **Step 1: Write README.md**

`README.md`:
```markdown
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
| `nodes.py` (Pydantic models) | Structured output (`with_structured_output`) — the most work-relevant pattern here, used three different ways |
| `.env` (`LANGCHAIN_*` vars) | LangSmith tracing — optional, but the fastest way to *see* state flow through a running graph |

## Roadmap (not built yet, natural next steps)

1. **Fan-out with `Send`** — parallelize `evaluate_sources`/`extract_facts` per-source instead of one batched call each
2. **`fetch_content` node** — pull full page text instead of relying on search-result snippets
3. **Multi-query planner** — decompose the question into sub-questions before searching
4. **Human-in-the-loop** — `interrupt()` before `generate_report` to review facts before the report is written
5. **Persistence/checkpointing** — add a checkpointer so runs are resumable and state is inspectable after the fact
```

- [ ] **Step 2: Run the full automated test suite**

Run: `pytest -v`
Expected: PASS (all tests across every module, ~23 passed)

- [ ] **Step 3: Manual end-to-end smoke test**

Run:
```bash
python main.py "what is the James Webb Space Telescope"
```
Expected: no crash; after some seconds a printed report appears with a summary, key findings, and a references section listing source URLs. This is the one deliberately non-mocked check, per the design's testing approach — it confirms the real Claude + DuckDuckGo integration works end to end, something the mocked unit tests can't verify.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "Add README with setup instructions and LangGraph concept map"
```
