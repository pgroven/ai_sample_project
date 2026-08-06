"""Command-line entrypoint.

    python main.py "the topic" --words 1200 --sources 10 --judge
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(), override=True)

from agent.evaluate import deterministic_checks, format_checks, judge_article  # noqa: E402
from agent.pipeline import ArticlePipeline  # noqa: E402


def check_env() -> None:
    missing = [k for k in ("OPENAI_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
    if missing:
        sys.exit(
            f"Missing environment variable(s): {', '.join(missing)}\n"
            "Copy .env.example to .env and fill them in."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Research a topic and write an article.")
    parser.add_argument("topic", help="What to write about")
    parser.add_argument("--words", type=int, default=900, help="Target word count")
    parser.add_argument("--sources", type=int, default=8, help="Max sources to scrape")
    parser.add_argument("--revisions", type=int, default=2, help="Max editorial revisions")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--tone", default="informative and concrete")
    parser.add_argument("--judge", action="store_true", help="Run the LLM-as-judge evaluation")
    args = parser.parse_args()

    check_env()

    pipeline = ArticlePipeline(model=args.model, on_progress=lambda m: print(f"  {m}"))
    report = pipeline.run(
        topic=args.topic,
        tone=args.tone,
        word_target=args.words,
        max_sources=args.sources,
        max_revisions=args.revisions,
    )

    print("\n" + "=" * 60)
    print(f"Topic:    {report.topic}")
    print(f"Output:   {report.output_path}")
    print(f"Tokens:   {report.total_tokens:,}  (~${report.estimated_cost_usd})")
    print("=" * 60)

    print("\nChecks")
    checks = deterministic_checks(report)
    for line in format_checks(checks):
        print(f"  {line}")
    print(f"\n  Scraped {checks['sources_scraped']}/{checks['sources_found']} sources "
          f"({checks['total_words_scraped']:,} words)")
    print(f"  Article: {checks['article_word_count']} words, {checks['citations']} citations")

    if report.errors:
        print("\nErrors")
        for err in report.errors:
            print(f"  - {err}")

    if args.judge and report.article:
        print("\nLLM judge")
        result = judge_article(report)
        print(f"  Overall score: {result.overall_score:.2f}")
        print(f"  Feedback: {result.feedback}")


if __name__ == "__main__":
    main()
