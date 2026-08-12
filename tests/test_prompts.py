"""Tests for prompt template functions."""
from prompts import (
    evaluate_sources_prompt,
    extract_facts_prompt,
    generate_report_prompt,
    rephrase_query_prompt,
)


def test_rephrase_query_prompt_includes_original_query():
    prompt = rephrase_query_prompt("best electric cars 2026")
    assert "best electric cars 2026" in prompt


def test_evaluate_sources_prompt_lists_all_sources():
    sources = [
        {"title": "A", "url": "http://a.com", "snippet": "snip a"},
        {"title": "B", "url": "http://b.com", "snippet": "snip b"},
    ]
    prompt = evaluate_sources_prompt(sources)
    assert "http://a.com" in prompt
    assert "http://b.com" in prompt


def test_extract_facts_prompt_includes_query_and_sources():
    sources = [
        {
            "title": "A",
            "url": "http://a.com",
            "snippet": "snip a",
            "trust_score": 8,
            "trust_reasoning": "reliable",
        }
    ]
    prompt = extract_facts_prompt("my question", sources)
    assert "my question" in prompt
    assert "http://a.com" in prompt


def test_generate_report_prompt_handles_empty_facts():
    prompt = generate_report_prompt("my question", [])
    assert "no facts" in prompt.lower()


def test_generate_report_prompt_includes_facts():
    facts = [{"text": "Fact one", "source_url": "http://a.com", "confidence": "high"}]
    prompt = generate_report_prompt("my question", facts)
    assert "Fact one" in prompt
    assert "http://a.com" in prompt
