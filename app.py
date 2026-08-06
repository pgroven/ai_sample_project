"""Streamlit front end.

The centrepiece is the stage rail: it mirrors the state machine one-for-one, so a
reviewer can watch the agent move plan -> search -> scrape -> index -> outline ->
draft -> review -> publish, including the loop back to draft when the editor
rejects a version.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(), override=True)

from agent.evaluate import deterministic_checks, judge_article  # noqa: E402
from agent.pipeline import ArticlePipeline  # noqa: E402

st.set_page_config(
    page_title="Research Agent",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

STAGES = [
    ("plan", "Plan", "Pick an angle, design the queries"),
    ("search", "Search", "Tavily, one call per query"),
    ("scrape", "Scrape", "Fetch and extract each page"),
    ("index", "Index", "Chunk and embed the corpus"),
    ("outline", "Outline", "Structure, grounded in sources"),
    ("draft", "Draft", "Write against retrieved context"),
    ("review", "Review", "Editor approves or sends back"),
    ("publish", "Publish", "Render and write to disk"),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,600;12..96,800&family=Inter+Tight:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --ink:      #12243B;
  --paper:    #EDF1F5;
  --card:     #FFFFFF;
  --moss:     #4A6F4E;
  --moss-dim: #4A6F4E22;
  --coral:    #C4533B;
  --muted:    #5F7186;
  --rule:     #D3DCE5;
}

.stApp { background: var(--paper); }
html, body, [class*="css"] { font-family: 'Inter Tight', system-ui, sans-serif; color: var(--ink); }

h1.wire-title {
  font-family: 'Bricolage Grotesque', sans-serif;
  font-weight: 800; font-size: 3.1rem; line-height: 0.95;
  letter-spacing: -0.035em; margin: 0 0 0.15rem 0; color: var(--ink);
}
p.wire-sub {
  font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
  letter-spacing: 0.16em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 1.6rem 0;
}

/* Stage rail --------------------------------------------------------- */
.rail { border-left: 2px solid var(--rule); padding-left: 1.1rem; margin: 0.4rem 0 0 0.4rem; }
.stage { position: relative; padding: 0.42rem 0; }
.stage::before {
  content: ''; position: absolute; left: -1.52rem; top: 0.78rem;
  width: 9px; height: 9px; border-radius: 50%;
  background: var(--paper); border: 2px solid var(--rule);
}
.stage.done::before { background: var(--moss); border-color: var(--moss); }
.stage.active::before {
  background: var(--coral); border-color: var(--coral);
  box-shadow: 0 0 0 5px #C4533B22;
}
.stage .name {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 600;
  font-size: 0.95rem; color: var(--muted);
}
.stage.done .name, .stage.active .name { color: var(--ink); }
.stage .hint { font-size: 0.75rem; color: var(--muted); opacity: 0.75; }

/* Cards -------------------------------------------------------------- */
.card {
  background: var(--card); border: 1px solid var(--rule);
  border-radius: 10px; padding: 1rem 1.15rem; margin-bottom: 0.7rem;
}
.card .k {
  font-family: 'JetBrains Mono', monospace; font-size: 0.66rem;
  letter-spacing: 0.13em; text-transform: uppercase; color: var(--muted);
}
.card .v {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
  font-size: 1.85rem; line-height: 1.1; margin-top: 0.15rem;
}
.pill {
  display: inline-block; font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem; padding: 0.16rem 0.5rem; border-radius: 4px;
  letter-spacing: 0.06em;
}
.pill.ok   { background: var(--moss-dim); color: var(--moss); }
.pill.bad  { background: #C4533B1A; color: var(--coral); }

.srow {
  background: var(--card); border: 1px solid var(--rule); border-left: 3px solid var(--moss);
  border-radius: 8px; padding: 0.6rem 0.85rem; margin-bottom: 0.45rem;
}
.srow.failed { border-left-color: var(--coral); }
.srow .t { font-weight: 600; font-size: 0.9rem; }
.srow .u { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: var(--muted);
           word-break: break-all; }

.logline {
  font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;
  color: var(--muted); padding: 0.12rem 0;
}

.stButton > button {
  background: var(--ink); color: var(--paper); border: none; border-radius: 8px;
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 600;
  padding: 0.55rem 1.4rem;
}
.stButton > button:hover { background: var(--moss); color: #fff; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


def render_rail(placeholder, current: str | None, done: set[str]) -> None:
    rows = ['<div class="rail">']
    for key, name, hint in STAGES:
        cls = "done" if key in done else ("active" if key == current else "")
        rows.append(
            f'<div class="stage {cls}"><div class="name">{name}</div>'
            f'<div class="hint">{hint}</div></div>'
        )
    rows.append("</div>")
    placeholder.markdown("".join(rows), unsafe_allow_html=True)


def stat(label: str, value: str) -> str:
    return f'<div class="card"><div class="k">{label}</div><div class="v">{value}</div></div>'


# --------------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown("### Run settings")
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    words = st.slider("Target length (words)", 400, 2000, 900, step=100)
    sources = st.slider("Sources to scrape", 3, 15, 8)
    revisions = st.slider("Max editorial revisions", 0, 3, 2)
    tone = st.text_input("Tone", "informative and concrete")
    run_judge = st.checkbox("Run LLM-as-judge after publishing", value=False)

    st.divider()
    keys_ok = bool(os.getenv("OPENAI_API_KEY")) and bool(os.getenv("TAVILY_API_KEY"))
    if keys_ok:
        st.markdown('<span class="pill ok">KEYS LOADED</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill bad">KEYS MISSING</span>', unsafe_allow_html=True)
        st.caption("Copy `.env.example` to `.env` and add OPENAI_API_KEY and TAVILY_API_KEY.")

    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url and "vocareum" in base_url:
        st.warning("OPENAI_BASE_URL points at Vocareum. Unset it to use api.openai.com.")

# ------------------------------------------------------------------------ head

st.markdown('<h1 class="wire-title">Research Agent</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="wire-sub">Searches the web · scrapes what it finds · writes from what it read</p>',
    unsafe_allow_html=True,
)

topic = st.text_input(
    "Topic",
    placeholder="What should the agent research and write about?",
    label_visibility="collapsed",
)
go = st.button("Run the pipeline", disabled=not keys_ok)

left, right = st.columns([1, 2.1], gap="large")
rail_slot = left.empty()
render_rail(rail_slot, None, set())

# ------------------------------------------------------------------------- run

if "report" not in st.session_state:
    st.session_state.report = None

if go and topic.strip():
    done: set[str] = set()
    state = {"current": None}
    log_slot = right.empty()
    lines: list[str] = []

    # Map a progress message back to the stage that emitted it.
    triggers = [
        ("Planning research", "plan"),
        ("Searching:", "search"),
        ("Found", "search"),
        ("Scraping", "scrape"),
        ("Scraped", "scrape"),
        ("Indexed", "index"),
        ("Building outline", "outline"),
        ("Outline:", "outline"),
        ("Drafting", "draft"),
        ("Revising", "draft"),
        ("Draft complete", "draft"),
        ("Editorial review", "review"),
        ("Review:", "review"),
        ("Saved to", "publish"),
    ]
    order = [s[0] for s in STAGES]

    def on_progress(msg: str) -> None:
        for prefix, stage in triggers:
            if msg.startswith(prefix):
                if state["current"] and state["current"] != stage:
                    # Mark everything up to the previous stage as finished.
                    done.add(state["current"])
                    if order.index(stage) > order.index(state["current"]):
                        for s in order[: order.index(stage)]:
                            done.add(s)
                state["current"] = stage
                break
        render_rail(rail_slot, state["current"], done)
        lines.append(f'<div class="logline">{msg}</div>')
        log_slot.markdown("".join(lines[-14:]), unsafe_allow_html=True)

    with st.spinner("Working…"):
        try:
            pipeline = ArticlePipeline(model=model, on_progress=on_progress)
            report = pipeline.run(
                topic=topic.strip(),
                tone=tone,
                word_target=words,
                max_sources=sources,
                max_revisions=revisions,
            )
            st.session_state.report = report
            st.session_state.judged = None
            render_rail(rail_slot, None, {s[0] for s in STAGES})
        except Exception as exc:  # noqa: BLE001
            st.error(f"The run stopped: {exc}")

# --------------------------------------------------------------------- results

report = st.session_state.report

if report:
    checks = deterministic_checks(report)
    duration = (report.finished_at - report.started_at).total_seconds() if report.finished_at else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(stat("Scraped", f"{checks['sources_scraped']}/{checks['sources_found']}"),
                unsafe_allow_html=True)
    c2.markdown(stat("Article words", f"{checks['article_word_count']}"), unsafe_allow_html=True)
    c3.markdown(stat("Tokens", f"{report.total_tokens:,}"), unsafe_allow_html=True)
    c4.markdown(stat("Cost", f"${report.estimated_cost_usd:.3f}"), unsafe_allow_html=True)

    tabs = st.tabs(["Article", "Sources", "Plan & outline", "Evaluation", "Run log"])

    with tabs[0]:
        if report.article:
            st.markdown(f"## {report.article.title}")
            if report.article.subtitle:
                st.caption(report.article.subtitle)
            st.markdown(report.article.body_markdown)
            if report.article.key_takeaways:
                st.markdown("**Key takeaways**")
                for t in report.article.key_takeaways:
                    st.markdown(f"- {t}")
            if report.output_path and Path(report.output_path).exists():
                st.download_button(
                    "Download Markdown",
                    Path(report.output_path).read_text(encoding="utf-8"),
                    file_name=Path(report.output_path).name,
                    mime="text/markdown",
                )
        else:
            st.info("This run did not produce an article. Check the run log.")

    with tabs[1]:
        for s in report.sources:
            cls = "srow" if s.scraped else "srow failed"
            status = (
                f'<span class="pill ok">{s.word_count} words</span>'
                if s.scraped
                else f'<span class="pill bad">{s.scrape_error or "not scraped"}</span>'
            )
            st.markdown(
                f'<div class="{cls}"><div class="t">{s.title}</div>'
                f'<div class="u">{s.url}</div><div style="margin-top:.35rem">{status}</div></div>',
                unsafe_allow_html=True,
            )
        if not report.sources:
            st.info("No sources were retrieved.")

    with tabs[2]:
        if report.plan:
            st.markdown(f"**Angle** — {report.plan.angle}")
            st.markdown("**Queries**")
            for q in report.plan.queries:
                st.markdown(f"- `{q.query}` — {q.rationale}")
        if report.outline:
            st.markdown(f"**Thesis** — {report.outline.thesis}")
            for sec in report.outline.sections:
                with st.expander(sec.heading):
                    for p in sec.key_points:
                        st.markdown(f"- {p}")
                    for u in sec.source_urls:
                        st.caption(u)

    with tabs[3]:
        if report.review:
            verdict = "approved" if report.review.approved else "changes requested"
            st.markdown(
                f"Editor: **{verdict}** · score **{report.review.score:.1f}/10** · "
                f"{report.revisions} revision pass(es)"
            )
            for s in report.review.strengths:
                st.markdown(f"- {s}")
            for f in report.review.required_fixes:
                st.markdown(f"- ⚠ {f}")

        st.markdown("**Deterministic checks**")
        st.json({k: v for k, v in checks.items() if k != "errors"})

        if checks["citations_not_in_research_set"]:
            st.error("Some cited URLs were not in the research set — a grounding failure.")

        if run_judge and report.article and st.session_state.get("judged") is None:
            with st.spinner("Judging…"):
                try:
                    st.session_state.judged = judge_article(report)
                except Exception as exc:  # noqa: BLE001
                    st.warning(f"Judge failed: {exc}")

        judged = st.session_state.get("judged")
        if judged:
            st.markdown(f"**LLM judge** — overall {judged.overall_score:.2f}")
            st.write(judged.feedback)

        st.caption(f"Wall clock: {duration:.1f}s")

    with tabs[4]:
        for line in report.step_log:
            st.markdown(f'<div class="logline">{line}</div>', unsafe_allow_html=True)
        if report.errors:
            st.markdown("**Errors**")
            for e in report.errors:
                st.markdown(f'<div class="logline">{e}</div>', unsafe_allow_html=True)
