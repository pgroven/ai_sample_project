"""Research -> scrape -> index -> outline -> draft -> review -> publish.

Important: every field the steps read or write MUST be declared on PipelineState.
Step.run() filters the returned dict against the TypedDict's annotations and
silently discards anything undeclared.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Callable, List, Optional, TypedDict, Union

from lib.llm import LLM
from lib.messages import SystemMessage, UserMessage
from lib.state_machine import EntryPoint, StateMachine, Step, Termination

from .schemas import (
    Article,
    ArticleOutline,
    ResearchPlan,
    ReviewVerdict,
    RunReport,
    Source,
)
from .tools import SourceIndex, save_article, scrape_many, web_search

# Rough blended rate for gpt-4o-mini, in USD per 1M tokens.
COST_PER_MILLION_TOKENS = 0.35


class PipelineState(TypedDict, total=False):
    topic: str
    tone: str
    word_target: int
    max_sources: int
    max_revisions: int
    model: str

    plan: Optional[ResearchPlan]
    sources: List[Source]
    index: Optional[SourceIndex]
    outline: Optional[ArticleOutline]
    article: Optional[Article]
    review: Optional[ReviewVerdict]

    revisions: int
    total_tokens: int
    output_path: Optional[str]
    step_log: List[str]
    errors: List[str]


class ArticlePipeline:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.4,
        on_progress: Optional[Callable[[str], None]] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.on_progress = on_progress or (lambda msg: None)
        self.workflow = self._build()

    # ----------------------------------------------------------------- utils

    def _log(self, state: PipelineState, message: str) -> None:
        self.on_progress(message)
        state.setdefault("step_log", []).append(f"{datetime.now():%H:%M:%S}  {message}")

    def _structured(self, state: PipelineState, system: str, user: str, schema):
        """One LLM call that must return an instance of `schema`."""
        llm = LLM(model=state.get("model", self.model), temperature=self.temperature)
        response = llm.invoke(
            [SystemMessage(content=system), UserMessage(content=user)],
            response_format=schema,
        )
        if response.token_usage:
            state["total_tokens"] = state.get("total_tokens", 0) + response.token_usage.total_tokens
        return schema.model_validate_json(response.content)

    @staticmethod
    def _context_block(index: Optional[SourceIndex], question: str, n: int = 6) -> str:
        if index is None:
            return "(no scraped context available)"
        hits = index.query(question, n_results=n)
        if not hits:
            return "(no scraped context available)"
        return "\n\n---\n\n".join(
            f"SOURCE: {h['title']} ({h['url']})\n{h['text']}" for h in hits
        )

    # ----------------------------------------------------------------- steps

    def _plan_step(self, state: PipelineState) -> PipelineState:
        self._log(state, f"Planning research for: {state['topic']}")
        try:
            plan = self._structured(
                state,
                system=(
                    "You are a research editor. Given a topic, choose a specific, "
                    "non-obvious angle and design search queries that will surface "
                    "concrete facts, figures and named examples rather than generic "
                    "overviews. Return 3 to 6 queries."
                ),
                user=f"Topic: {state['topic']}\nIntended tone: {state.get('tone', 'informative')}",
                schema=ResearchPlan,
            )
            self._log(state, f"Angle: {plan.angle} ({len(plan.queries)} queries)")
            return {"plan": plan}
        except Exception as exc:  # noqa: BLE001
            state.setdefault("errors", []).append(f"Planning failed: {exc}")
            fallback = ResearchPlan(
                topic=state["topic"],
                angle="General overview",
                queries=[],
            )
            return {"plan": fallback}

    def _search_step(self, state: PipelineState) -> PipelineState:
        plan: ResearchPlan = state["plan"]
        queries = [q.query for q in plan.queries] or [state["topic"]]
        seen, sources = set(), []

        for query in queries:
            self._log(state, f"Searching: {query}")
            try:
                for source in web_search(query, max_results=5):
                    if source.url not in seen:
                        seen.add(source.url)
                        sources.append(source)
            except Exception as exc:  # noqa: BLE001
                state.setdefault("errors", []).append(f"Search failed for '{query}': {exc}")

        limit = state.get("max_sources", 8)
        self._log(state, f"Found {len(sources)} unique results, keeping {min(len(sources), limit)}")
        return {"sources": sources[:limit]}

    def _scrape_step(self, state: PipelineState) -> PipelineState:
        urls = [s.url for s in state.get("sources", [])]
        if not urls:
            state.setdefault("errors", []).append("No URLs to scrape")
            return {"sources": []}

        self._log(state, f"Scraping {len(urls)} pages")
        scraped = scrape_many(urls, limit=len(urls))

        # Keep the search snippet as a fallback when extraction produced nothing.
        by_url = {s.url: s for s in state.get("sources", [])}
        for source in scraped:
            original = by_url.get(source.url)
            if original and not source.snippet:
                source.snippet = original.snippet
            if not source.scraped and original and original.snippet:
                source.content = original.snippet
                source.word_count = len(original.snippet.split())

        ok = sum(1 for s in scraped if s.scraped)
        self._log(state, f"Scraped {ok}/{len(scraped)} pages successfully")
        return {"sources": scraped}

    def _index_step(self, state: PipelineState) -> PipelineState:
        index = SourceIndex()
        backend = index.build(state.get("sources", []))
        words = sum(s.word_count for s in state.get("sources", []))
        self._log(state, f"Indexed {words:,} words (backend: {backend})")
        return {"index": index}

    def _outline_step(self, state: PipelineState) -> PipelineState:
        plan: ResearchPlan = state["plan"]
        context = self._context_block(state.get("index"), f"{state['topic']} {plan.angle}", n=8)
        catalogue = "\n".join(
            f"- {s.title} ({s.url}) [{s.word_count} words]" for s in state.get("sources", [])
        )

        self._log(state, "Building outline")
        try:
            outline = self._structured(
                state,
                system=(
                    "You are an editor. Build an article outline grounded strictly in "
                    "the supplied research context. Attach the supporting source URLs "
                    "to each section. Do not invent facts or sources."
                ),
                user=(
                    f"Topic: {state['topic']}\nAngle: {plan.angle}\n"
                    f"Target length: {state.get('word_target', 900)} words\n\n"
                    f"AVAILABLE SOURCES:\n{catalogue}\n\n"
                    f"RESEARCH CONTEXT:\n{context}"
                ),
                schema=ArticleOutline,
            )
            self._log(state, f"Outline: {len(outline.sections)} sections")
            return {"outline": outline}
        except Exception as exc:  # noqa: BLE001
            state.setdefault("errors", []).append(f"Outline failed: {exc}")
            return {"outline": None}

    def _draft_step(self, state: PipelineState) -> PipelineState:
        outline: Optional[ArticleOutline] = state.get("outline")
        revisions = state.get("revisions", 0)
        review: Optional[ReviewVerdict] = state.get("review")

        query = outline.thesis if outline else state["topic"]
        context = self._context_block(state.get("index"), query, n=10)

        fix_block = ""
        if review and review.required_fixes:
            fix_block = (
                "\n\nThis is a revision. The editor requires these fixes:\n"
                + "\n".join(f"- {f}" for f in review.required_fixes)
            )

        outline_json = outline.model_dump_json(indent=2) if outline else "(no outline)"
        self._log(state, "Drafting" if revisions == 0 else f"Revising (pass {revisions + 1})")

        try:
            article = self._structured(
                state,
                system=(
                    "You are a writer. Write the article in Markdown, grounded only in "
                    "the research context provided. Cite sources inline as [n] and list "
                    "the matching URLs in sources_cited, in order. If the context does "
                    f"not support a claim, leave it out. Tone: {state.get('tone', 'informative')}."
                ),
                user=(
                    f"Target length: {state.get('word_target', 900)} words\n\n"
                    f"OUTLINE:\n{outline_json}\n\n"
                    f"RESEARCH CONTEXT:\n{context}{fix_block}"
                ),
                schema=Article,
            )
            self._log(state, f"Draft complete: {len(article.body_markdown.split())} words")
            return {"article": article}
        except Exception as exc:  # noqa: BLE001
            state.setdefault("errors", []).append(f"Draft failed: {exc}")
            return {"article": None}

    def _review_step(self, state: PipelineState) -> PipelineState:
        article: Optional[Article] = state.get("article")
        if article is None:
            return {"review": ReviewVerdict(approved=True, score=0.0,
                                            required_fixes=["Draft step produced nothing"])}

        context = self._context_block(state.get("index"), article.title, n=8)
        self._log(state, "Editorial review")

        try:
            verdict = self._structured(
                state,
                system=(
                    "You are a strict editor. Judge the draft on: factual grounding in "
                    "the research context, whether citations point at real supplied "
                    "sources, structure, and readability. Approve only if it is "
                    "publishable as-is. Score 0-10."
                ),
                user=(
                    f"DRAFT:\n{article.body_markdown[:8000]}\n\n"
                    f"CITED SOURCES:\n{json.dumps(article.sources_cited, indent=2)}\n\n"
                    f"RESEARCH CONTEXT:\n{context}"
                ),
                schema=ReviewVerdict,
            )
            self._log(
                state,
                f"Review: {'approved' if verdict.approved else 'changes requested'} "
                f"(score {verdict.score:.1f})",
            )
            return {"review": verdict, "revisions": state.get("revisions", 0) + 1}
        except Exception as exc:  # noqa: BLE001
            state.setdefault("errors", []).append(f"Review failed: {exc}")
            return {"review": ReviewVerdict(approved=True, score=0.0),
                    "revisions": state.get("revisions", 0) + 1}

    def _publish_step(self, state: PipelineState) -> PipelineState:
        article: Optional[Article] = state.get("article")
        if article is None:
            state.setdefault("errors", []).append("Nothing to publish")
            return {"output_path": None}

        sources = state.get("sources", [])
        review = state.get("review")

        lines = [f"# {article.title}", ""]
        if article.subtitle:
            lines += [f"*{article.subtitle}*", ""]
        lines += [article.body_markdown, ""]

        if article.key_takeaways:
            lines += ["## Key takeaways", ""]
            lines += [f"- {t}" for t in article.key_takeaways]
            lines += [""]

        lines += ["## Sources", ""]
        cited = article.sources_cited or [s.url for s in sources if s.scraped]
        for i, url in enumerate(cited, start=1):
            match = next((s for s in sources if s.url == url), None)
            label = match.title if match else url
            lines.append(f"{i}. [{label}]({url})")

        lines += [
            "",
            "---",
            "",
            f"Generated {datetime.now():%Y-%m-%d %H:%M}  ",
            f"Sources scraped: {sum(1 for s in sources if s.scraped)}/{len(sources)}  ",
            f"Editorial score: {review.score:.1f}/10  " if review else "",
            f"Tokens used: {state.get('total_tokens', 0):,}",
        ]

        path = save_article(article.title, "\n".join(lines))
        self._log(state, f"Saved to {path}")
        return {"output_path": path}

    # ----------------------------------------------------------------- graph

    def _build(self) -> StateMachine[PipelineState]:
        machine = StateMachine[PipelineState](PipelineState)

        entry = EntryPoint[PipelineState]()
        plan = Step[PipelineState]("plan", self._plan_step)
        search = Step[PipelineState]("search", self._search_step)
        scrape = Step[PipelineState]("scrape", self._scrape_step)
        index = Step[PipelineState]("index", self._index_step)
        outline = Step[PipelineState]("outline", self._outline_step)
        draft = Step[PipelineState]("draft", self._draft_step)
        review = Step[PipelineState]("review", self._review_step)
        publish = Step[PipelineState]("publish", self._publish_step)
        end = Termination[PipelineState]()

        machine.add_steps([entry, plan, search, scrape, index, outline, draft, review, publish, end])

        machine.connect(entry, plan)
        machine.connect(plan, search)
        machine.connect(search, scrape)
        machine.connect(scrape, index)
        machine.connect(index, outline)
        machine.connect(outline, draft)
        machine.connect(draft, review)

        def revise_or_publish(state: PipelineState) -> Union[Step[PipelineState], str]:
            verdict: Optional[ReviewVerdict] = state.get("review")
            budget_left = state.get("revisions", 0) < state.get("max_revisions", 2)
            if verdict and not verdict.approved and budget_left:
                return draft
            return publish

        machine.connect(review, [draft, publish], revise_or_publish)
        machine.connect(publish, end)

        return machine

    # ------------------------------------------------------------------ run

    def run(
        self,
        topic: str,
        tone: str = "informative and concrete",
        word_target: int = 900,
        max_sources: int = 8,
        max_revisions: int = 2,
    ) -> RunReport:
        started = datetime.now()
        initial: PipelineState = {
            "topic": topic,
            "tone": tone,
            "word_target": word_target,
            "max_sources": max_sources,
            "max_revisions": max_revisions,
            "model": self.model,
            "sources": [],
            "revisions": 0,
            "total_tokens": 0,
            "step_log": [],
            "errors": [],
        }

        run_obj = self.workflow.run(initial)
        final = run_obj.get_final_state() or initial

        tokens = final.get("total_tokens", 0)
        return RunReport(
            topic=topic,
            started_at=started,
            finished_at=datetime.now(),
            plan=final.get("plan"),
            sources=final.get("sources", []),
            outline=final.get("outline"),
            article=final.get("article"),
            review=final.get("review"),
            revisions=final.get("revisions", 0),
            total_tokens=tokens,
            estimated_cost_usd=round(tokens / 1_000_000 * COST_PER_MILLION_TOKENS, 4),
            output_path=final.get("output_path"),
            step_log=final.get("step_log", []),
            errors=final.get("errors", []),
        )
