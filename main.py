"""CLI entry point for the research assistant.

Usage: python main.py "your research question"
"""
import argparse

from config import get_anthropic_api_key
from graph import build_graph


def main() -> None:
    get_anthropic_api_key()  # fail fast if not set

    parser = argparse.ArgumentParser(
        description=(
            "Research a question by searching the web, evaluating source "
            "trustworthiness, extracting facts, and generating a cited report."
        )
    )
    parser.add_argument("question", help="The research question to investigate")
    args = parser.parse_args()

    app = build_graph()
    initial_state = {
        "query": args.question,
        "original_query": args.question,
        "retry_count": 0,
        "sources": [],
        "scored_sources": [],
        "facts": [],
        "report": "",
    }
    final_state = app.invoke(initial_state)

    print(final_state["report"])


if __name__ == "__main__":
    main()
