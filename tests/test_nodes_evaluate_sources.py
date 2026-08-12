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


def test_evaluate_sources_handles_llm_failure_gracefully(capsys):
    fake_llm = MagicMock()
    fake_llm.with_structured_output.side_effect = RuntimeError("boom")

    with patch("nodes._llm", return_value=fake_llm):
        result = evaluate_sources(
            _state_with_sources([{"title": "A", "url": "http://a.com", "snippet": "s"}])
        )

    assert result == {"scored_sources": []}
    captured = capsys.readouterr()
    assert "evaluate_sources: structured output call failed:" in captured.err


def test_evaluate_sources_handles_score_source_count_mismatch():
    sources = [
        {"title": "A", "url": "http://a.com", "snippet": "snip a"},
        {"title": "B", "url": "http://b.com", "snippet": "snip b"},
        {"title": "C", "url": "http://c.com", "snippet": "snip c"},
    ]

    fake_result = MagicMock()
    # Return only 1 score instead of 3
    fake_result.scores = [
        MagicMock(trust_score=9, trust_reasoning="reliable outlet"),
    ]
    fake_structured_llm = MagicMock()
    fake_structured_llm.invoke.return_value = fake_result
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured_llm

    with patch("nodes._llm", return_value=fake_llm):
        result = evaluate_sources(_state_with_sources(sources))

    assert result == {"scored_sources": []}
