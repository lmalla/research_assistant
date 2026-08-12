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
