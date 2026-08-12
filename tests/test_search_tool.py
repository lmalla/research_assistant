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
