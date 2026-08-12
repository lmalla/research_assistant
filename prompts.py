"""Prompt templates for each Claude call in the research assistant graph."""
from state import Fact, ScoredSource, Source


def rephrase_query_prompt(original_query: str) -> str:
    return (
        "A web search for the following research question did not turn up "
        f'enough trustworthy sources:\n\n"{original_query}"\n\n'
        "Rewrite it as a single broader or differently-phrased search query "
        "that is more likely to surface reliable results. "
        "Reply with only the rewritten query, no extra text."
    )


def evaluate_sources_prompt(sources: list[Source]) -> str:
    listed = "\n".join(
        f"{i}. title: {s['title']}\n   url: {s['url']}\n   snippet: {s['snippet']}"
        for i, s in enumerate(sources)
    )
    return (
        "Score the trustworthiness of each of the following web sources on "
        "a scale of 0-10, where 10 is a highly reliable source (e.g. "
        "government, academic, established news/reference outlets) and 0 is "
        "spam, SEO content farms, or unverifiable sources. Give a one-line "
        "reason for each score.\n\n"
        f"{listed}\n\n"
        "Return one entry per source, in the same order they were given."
    )


def extract_facts_prompt(query: str, sources: list[ScoredSource]) -> str:
    listed = "\n".join(f"- url: {s['url']}\n  snippet: {s['snippet']}" for s in sources)
    return (
        f'Research question: "{query}"\n\n'
        "Extract the key facts relevant to this question from the sources "
        "below. Each fact must be tagged with the exact source url it came "
        "from and a confidence level (high, medium, or low) based on how "
        "directly the snippet supports it. If the sources do not contain "
        "enough information to answer the question, return an empty list "
        "rather than inventing facts.\n\n"
        f"{listed}"
    )


def generate_report_prompt(query: str, facts: list[Fact]) -> str:
    if not facts:
        listed = "(no facts were extracted from trustworthy sources)"
    else:
        listed = "\n".join(
            f"- {f['text']} (source: {f['source_url']}, confidence: {f['confidence']})"
            for f in facts
        )
    return (
        f'Research question: "{query}"\n\n'
        "Using only the facts below, write a concise, well-organized report "
        "that answers the question. Include a short summary, a key findings "
        "section citing sources inline, and end with a References section "
        "listing each source url. If there are no facts, say plainly that "
        "insufficient reliable sources were found rather than guessing.\n\n"
        f"Facts:\n{listed}"
    )
