"""LangGraph node functions for the research assistant."""
from langchain_anthropic import ChatAnthropic

from config import MODEL_NAME, SEARCH_RESULT_COUNT
from prompts import rephrase_query_prompt
from search_tool import search_web_ddg
from state import ResearchState


def _llm() -> ChatAnthropic:
    """Build a fresh Claude client. Called per-invocation (not cached at
    module scope) so tests can patch it cleanly for each node.
    """
    return ChatAnthropic(model=MODEL_NAME, temperature=0)


def search_web(state: ResearchState) -> dict:
    """Search the web for the current query.

    retry_count reflects how many search attempts have completed so far
    (0 before the first attempt). On any attempt after the first, the
    original question is rephrased via Claude before searching again —
    this is why the increment happens here rather than in the routing
    function: add_conditional_edges routing functions can only choose the
    next node, they cannot write state, so any state change the loop
    needs must happen in a node.
    """
    attempts_so_far = state["retry_count"]

    if attempts_so_far == 0:
        query = state["query"]
    else:
        prompt = rephrase_query_prompt(state["original_query"])
        response = _llm().invoke(prompt)
        query = response.content.strip()

    sources = search_web_ddg(query, max_results=SEARCH_RESULT_COUNT)
    return {"sources": sources, "query": query, "retry_count": attempts_so_far + 1}
