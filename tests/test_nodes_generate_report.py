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
