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
