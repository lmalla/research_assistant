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


def test_extract_facts_handles_llm_failure_gracefully(capsys):
    fake_llm = MagicMock()
    fake_llm.with_structured_output.side_effect = RuntimeError("boom")

    with patch("nodes._llm", return_value=fake_llm):
        result = extract_facts(
            _state([{"title": "A", "url": "http://a.com", "snippet": "s", "trust_score": 8, "trust_reasoning": "r"}])
        )

    assert result == {"facts": []}
    captured = capsys.readouterr()
    assert "extract_facts: structured output call failed:" in captured.err
