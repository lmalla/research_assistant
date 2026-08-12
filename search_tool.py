"""DuckDuckGo web search wrapper. Free, no API key required."""
from duckduckgo_search import DDGS

from state import Source


def search_web_ddg(query: str, max_results: int = 8) -> list[Source]:
    """Search DuckDuckGo and normalize results into Source dicts.

    Returns an empty list (rather than raising) if the search fails, so
    callers can treat "no results" and "search error" the same way.
    """
    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
    except Exception:
        return []

    sources: list[Source] = []
    for item in raw_results:
        sources.append(
            {
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", ""),
            }
        )
    return sources
