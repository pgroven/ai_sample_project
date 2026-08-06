"""Evaluation harness.

Two layers:
  1. Deterministic checks that need no LLM call - did we scrape anything, are the
     cited URLs actually in the research set, did we hit the word target.
  2. The course AgentEvaluator's LLM-as-judge pass over the finished article.
"""

from __future__ import annotations

from typing import Dict, List

from lib.evaluation import AgentEvaluator, EvaluationResult, TestCase

from .schemas import RunReport


def deterministic_checks(report: RunReport) -> Dict[str, object]:
    """Cheap, reproducible assertions about a run. No API calls."""
    sources = report.sources
    scraped = [s for s in sources if s.scraped]
    article = report.article

    cited = article.sources_cited if article else []
    known_urls = {s.url for s in sources}
    hallucinated = [url for url in cited if url not in known_urls]

    word_count = len(article.body_markdown.split()) if article else 0

    return {
        "produced_article": article is not None,
        "sources_found": len(sources),
        "sources_scraped": len(scraped),
        "scrape_success_rate": round(len(scraped) / len(sources), 2) if sources else 0.0,
        "total_words_scraped": sum(s.word_count for s in sources),
        "article_word_count": word_count,
        "citations": len(cited),
        "citations_not_in_research_set": hallucinated,
        "grounded": len(hallucinated) == 0 and len(cited) > 0,
        "revisions": report.revisions,
        "editorial_score": report.review.score if report.review else None,
        "file_written": bool(report.output_path),
        "errors": report.errors,
    }


def judge_article(report: RunReport) -> EvaluationResult:
    """LLM-as-judge scoring of the finished article. Costs one API call."""
    if report.article is None:
        raise ValueError("Run produced no article to evaluate")

    duration = 0.0
    if report.finished_at:
        duration = (report.finished_at - report.started_at).total_seconds()

    test_case = TestCase(
        id="article-research",
        description=(
            "Research a topic on the live web, scrape the results, and write a "
            "well-structured, source-grounded article in Markdown."
        ),
        user_query=report.topic,
        expected_tools=["web_search", "scrape_page", "save_article"],
    )

    return AgentEvaluator().evaluate_final_response(
        test_case=test_case,
        agent_response=report.article.body_markdown,
        execution_time=duration,
        total_tokens=report.total_tokens,
    )


def format_checks(checks: Dict[str, object]) -> List[str]:
    """Render the deterministic checks as pass/fail lines for the CLI."""
    rules = [
        ("Produced an article", checks["produced_article"]),
        ("Scraped at least one page", checks["sources_scraped"] > 0),
        ("Every citation is a real source", checks["grounded"]),
        ("Wrote the file to disk", checks["file_written"]),
        ("No errors during the run", not checks["errors"]),
    ]
    return [f"{'PASS' if ok else 'FAIL'}  {label}" for label, ok in rules]
