"""LangGraph node functions for the research assistant."""
import sys
from typing import Literal

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

from config import MAX_RETRIES, MIN_GOOD_SOURCES, MODEL_NAME, SEARCH_RESULT_COUNT, TRUST_THRESHOLD
from prompts import (
    evaluate_sources_prompt,
    extract_facts_prompt,
    generate_report_prompt,
    rephrase_query_prompt,
)
from search_tool import search_web_ddg
from state import Fact, ResearchState, ScoredSource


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


class _ExtractedFact(BaseModel):
    text: str
    source_url: str
    confidence: Literal["high", "medium", "low"]


class _ExtractedFacts(BaseModel):
    facts: list[_ExtractedFact]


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
    except Exception as e:
        print(f"evaluate_sources: structured output call failed: {e}", file=sys.stderr)
        return {"scored_sources": []}

    if len(scores) != len(sources):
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
    except Exception as e:
        print(f"extract_facts: structured output call failed: {e}", file=sys.stderr)
        return {"facts": []}

    facts: list[Fact] = [
        {"text": f.text, "source_url": f.source_url, "confidence": f.confidence}
        for f in extracted
    ]
    return {"facts": facts}


def generate_report(state: ResearchState) -> dict:
    """Synthesize the extracted facts into a final cited report."""
    prompt = generate_report_prompt(state["original_query"], state["facts"])
    response = _llm().invoke(prompt)
    return {"report": response.content}
