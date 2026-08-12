"""Wires the ResearchState nodes into a LangGraph StateGraph.

This is the file to read to see the whole graph shape at a glance:

    START -> search_web -> evaluate_sources --(enough sources)--> extract_facts -> generate_report -> END
                    ^                        |
                    +----(not enough, retry)-+
"""
from langgraph.graph import END, START, StateGraph

from nodes import (
    evaluate_sources,
    extract_facts,
    generate_report,
    search_web,
    should_retry_search,
)
from state import ResearchState


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("search_web", search_web)
    graph.add_node("evaluate_sources", evaluate_sources)
    graph.add_node("extract_facts", extract_facts)
    graph.add_node("generate_report", generate_report)

    graph.add_edge(START, "search_web")
    graph.add_edge("search_web", "evaluate_sources")
    graph.add_conditional_edges(
        "evaluate_sources",
        should_retry_search,
        {"retry": "search_web", "continue": "extract_facts"},
    )
    graph.add_edge("extract_facts", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()
