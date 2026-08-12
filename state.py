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
