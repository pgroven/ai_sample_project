"""Structured output schemas.

Every LLM step in the pipeline returns one of these rather than free text, so the
orchestrator can branch on typed fields instead of parsing prose.
"""

from typing import List, Optional
from datetime import datetime

from pydantic import BaseModel, Field


class SearchQuery(BaseModel):
    """One angle the researcher wants to investigate."""

    query: str = Field(description="The literal string to send to the search engine")
    rationale: str = Field(description="Why this angle matters for the article")


class ResearchPlan(BaseModel):
    """Produced before any searching happens, so the run is auditable."""

    topic: str
    angle: str = Field(description="The specific thesis or framing for the article")
    queries: List[SearchQuery] = Field(description="Between 3 and 6 search queries")


class Source(BaseModel):
    """A single web page, after search and (optionally) scraping."""

    url: str
    title: str = ""
    snippet: str = ""
    content: str = Field(default="", description="Full text, populated by the scraper")
    scraped: bool = False
    scrape_error: Optional[str] = None
    word_count: int = 0


class OutlineSection(BaseModel):
    heading: str
    key_points: List[str]
    source_urls: List[str] = Field(
        default_factory=list,
        description="URLs from the research set that support this section",
    )


class ArticleOutline(BaseModel):
    title: str
    thesis: str
    sections: List[OutlineSection]


class Article(BaseModel):
    """The final deliverable."""

    title: str
    subtitle: str = ""
    body_markdown: str = Field(description="Full article body in Markdown")
    key_takeaways: List[str] = Field(default_factory=list)
    sources_cited: List[str] = Field(default_factory=list)


class ReviewVerdict(BaseModel):
    """Editor pass. Drives the revise-or-publish branch in the state machine."""

    approved: bool
    score: float = Field(ge=0.0, le=10.0)
    strengths: List[str] = Field(default_factory=list)
    required_fixes: List[str] = Field(
        default_factory=list,
        description="Empty when approved is True",
    )


class RunReport(BaseModel):
    """Everything the UI needs to render one completed run."""

    topic: str
    started_at: datetime
    finished_at: Optional[datetime] = None
    plan: Optional[ResearchPlan] = None
    sources: List[Source] = Field(default_factory=list)
    outline: Optional[ArticleOutline] = None
    article: Optional[Article] = None
    review: Optional[ReviewVerdict] = None
    revisions: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    output_path: Optional[str] = None
    step_log: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
