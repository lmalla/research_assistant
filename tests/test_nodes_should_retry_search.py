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


def test_retries_at_max_retries_boundary():
    state = _state([_scored(2)], retry_count=MAX_RETRIES)
    assert should_retry_search(state) == "retry"


def test_stops_retrying_once_max_retries_reached():
    state = _state([_scored(2)], retry_count=MAX_RETRIES + 1)
    assert should_retry_search(state) == "continue"
