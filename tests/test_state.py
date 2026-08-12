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
