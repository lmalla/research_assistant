"""Tests for main.py's CLI entry point."""
import sys
from unittest.mock import MagicMock, patch

import main


def test_main_invokes_graph_with_initial_state_and_prints_report(capsys):
    fake_app = MagicMock()
    fake_app.invoke.return_value = {"report": "final report text"}

    with patch("main.get_anthropic_api_key"), patch(
        "main.build_graph", return_value=fake_app
    ), patch.object(sys, "argv", ["main.py", "what is langgraph"]):
        main.main()

    fake_app.invoke.assert_called_once_with(
        {
            "query": "what is langgraph",
            "original_query": "what is langgraph",
            "retry_count": 0,
            "sources": [],
            "scored_sources": [],
            "facts": [],
            "report": "",
        }
    )
    captured = capsys.readouterr()
    assert "final report text" in captured.out


def test_main_checks_for_api_key_before_building_graph():
    call_order = []

    def track_api_key_check():
        call_order.append("api_key_check")

    def track_build_graph():
        call_order.append("build_graph")
        fake_app = MagicMock()
        fake_app.invoke.return_value = {"report": "r"}
        return fake_app

    with patch("main.get_anthropic_api_key", side_effect=track_api_key_check), patch(
        "main.build_graph", side_effect=track_build_graph
    ), patch.object(sys, "argv", ["main.py", "q"]):
        main.main()

    # Verify API key check was called before build_graph
    assert call_order == ["api_key_check", "build_graph"]
