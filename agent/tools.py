"""Tool implementations.
"""

from __future__ import annotations

import os
import re
import time
import urllib.robotparser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests

from lib.tooling import tool

from .schemas import Source

USER_AGENT = os.getenv(
    "SCRAPER_USER_AGENT",
    "ArticleResearchAgent/1.0 (+research bot; contact: set SCRAPER_USER_AGENT)",
)
REQUEST_TIMEOUT = int(os.getenv("SCRAPER_TIMEOUT", "20"))
POLITENESS_DELAY = float(os.getenv("SCRAPER_DELAY_SECONDS", "1.0"))
MAX_CHARS_PER_PAGE = int(os.getenv("SCRAPER_MAX_CHARS", "20000"))

_robots_cache: Dict[str, urllib.robotparser.RobotFileParser] = {}
_last_request_at: Dict[str, float] = {}


# --------------------------------------------------------------------------- #
# Web search (Tavily)
# --------------------------------------------------------------------------- #

def web_search(query: str, max_results: int = 6, search_depth: str = "advanced") -> List[Source]:
    """Search the web via Tavily and return Source objects (content not yet filled)."""
    from tavily import TavilyClient

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is not set. Add it to your .env file.")

    client = TavilyClient(api_key=api_key)
    raw = client.search(
        query=query,
        search_depth=search_depth,
        max_results=max_results,
        include_answer=False,
        include_raw_content=False,
        include_images=False,
    )

    sources: List[Source] = []
    for item in raw.get("results", []):
        url = item.get("url", "")
        if not url:
            continue
        sources.append(
            Source(
                url=url,
                title=item.get("title", "") or url,
                snippet=(item.get("content", "") or "")[:1000],
            )
        )
    return sources


# --------------------------------------------------------------------------- #
# Scraping
# --------------------------------------------------------------------------- #

def _robots_allows(url: str) -> bool:
    """Check robots.txt before fetching. Fail open if robots.txt is unreachable."""
    if os.getenv("SCRAPER_IGNORE_ROBOTS", "").lower() in {"1", "true", "yes"}:
        return True

    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"

    if origin not in _robots_cache:
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(urljoin(origin, "/robots.txt"))
        try:
            parser.read()
        except Exception:
            # No reachable robots.txt: treat as unrestricted, which is the
            # conventional reading of the standard.
            parser.allow_all = True
        _robots_cache[origin] = parser

    try:
        return _robots_cache[origin].can_fetch(USER_AGENT, url)
    except Exception:
        return True


def _throttle(url: str) -> None:
    """One request per host per POLITENESS_DELAY seconds."""
    host = urlparse(url).netloc
    elapsed = time.time() - _last_request_at.get(host, 0.0)
    if elapsed < POLITENESS_DELAY:
        time.sleep(POLITENESS_DELAY - elapsed)
    _last_request_at[host] = time.time()


def _clean_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _extract_with_trafilatura(html: str, url: str) -> Optional[str]:
    try:
        import trafilatura
    except ImportError:
        return None
    try:
        extracted = trafilatura.extract(
            html, url=url, include_comments=False, include_tables=True
        )
        return extracted or None
    except Exception:
        return None


def _extract_with_bs4(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()

    # Prefer a semantic container when the page provides one.
    container = soup.find("article") or soup.find("main") or soup.body or soup
    return container.get_text(separator="\n")


def _extract_via_tavily(url: str) -> Optional[str]:
    """Tavily's /extract endpoint. Handles JS-rendered pages the plain fetch can't."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return None
    try:
        from tavily import TavilyClient

        result = TavilyClient(api_key=api_key).extract(urls=[url])
        for entry in result.get("results", []):
            content = entry.get("raw_content") or ""
            if content.strip():
                return content
    except Exception:
        return None
    return None


def scrape_page(url: str) -> Source:
    """Fetch a URL and extract its readable text.

    Order of attempts: direct fetch + trafilatura, then BeautifulSoup on the same
    HTML, then Tavily's extract endpoint as a last resort for JS-heavy pages.
    """
    source = Source(url=url, title=url)

    if not _robots_allows(url):
        source.scrape_error = "Blocked by robots.txt"
        return source

    html = ""
    try:
        _throttle(url)
        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        response.raise_for_status()
        if "html" not in response.headers.get("Content-Type", "").lower():
            source.scrape_error = "Not an HTML document"
            return source
        html = response.text
    except Exception as exc:  # noqa: BLE001 - surfaced to the user, not swallowed
        source.scrape_error = f"Fetch failed: {exc}"

    text = ""
    if html:
        from bs4 import BeautifulSoup

        title_tag = BeautifulSoup(html, "html.parser").find("title")
        if title_tag and title_tag.text.strip():
            source.title = title_tag.text.strip()

        text = _extract_with_trafilatura(html, url) or _extract_with_bs4(html)

    if not text or len(text.split()) < 50:
        fallback = _extract_via_tavily(url)
        if fallback:
            text = fallback
            source.scrape_error = None

    text = _clean_text(text)
    if not text:
        source.scrape_error = source.scrape_error or "No extractable text found"
        return source

    source.content = text[:MAX_CHARS_PER_PAGE]
    source.word_count = len(source.content.split())
    source.scraped = True
    source.scrape_error = None
    return source


def scrape_many(urls: List[str], limit: int = 8) -> List[Source]:
    """Scrape a batch of URLs, keeping going past individual failures."""
    return [scrape_page(url) for url in urls[:limit]]


# --------------------------------------------------------------------------- #
# Retrieval over the scraped corpus
# --------------------------------------------------------------------------- #

class SourceIndex:
    """Chunk-level retrieval over scraped pages.

    Uses ChromaDB when it is installed. Falls back to
    TF-style keyword scoring so the pipeline still runs on a machine where the
    chromadb wheel won't build.
    """

    def __init__(self, collection_name: str = "article_sources"):
        self.collection_name = collection_name
        self.backend = "keyword"
        self._store = None
        self._chunks: List[Dict[str, str]] = []

    def __deepcopy__(self, memo):
        # StateMachine.run() deepcopies the whole state to build a snapshot after
        # every step. A live ChromaDB collection handle is not deepcopy-able, and
        # the index is read-only once built, so share the reference instead.
        return self

    @staticmethod
    def _chunk(text: str, size: int = 1200, overlap: int = 150) -> List[str]:
        chunks, start = [], 0
        while start < len(text):
            chunks.append(text[start : start + size])
            start += size - overlap
        return [c for c in chunks if c.strip()]

    def build(self, sources: List[Source]) -> str:
        self._chunks = []
        for source in sources:
            if not source.scraped or not source.content:
                continue
            for i, chunk in enumerate(self._chunk(source.content)):
                self._chunks.append(
                    {"id": f"{abs(hash(source.url))}-{i}", "text": chunk, "url": source.url,
                     "title": source.title}
                )

        if not self._chunks:
            return "keyword"

        try:
            import chromadb
            from chromadb.utils import embedding_functions

            client = chromadb.EphemeralClient()
            embed_fn = embedding_functions.OpenAIEmbeddingFunction(
                api_key=os.getenv("CHROMA_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY"),
                model_name="text-embedding-3-small",
            )
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._store = client.create_collection(
                name=self.collection_name, embedding_function=embed_fn
            )
            self._store.add(
                ids=[c["id"] for c in self._chunks],
                documents=[c["text"] for c in self._chunks],
                metadatas=[{"url": c["url"], "title": c["title"]} for c in self._chunks],
            )
            self.backend = "chromadb"
        except Exception:
            self.backend = "keyword"

        return self.backend

    def query(self, question: str, n_results: int = 5) -> List[Dict[str, str]]:
        if not self._chunks:
            return []

        if self.backend == "chromadb" and self._store is not None:
            try:
                result = self._store.query(query_texts=[question], n_results=n_results)
                return [
                    {"text": doc, "url": meta.get("url", ""), "title": meta.get("title", "")}
                    for doc, meta in zip(result["documents"][0], result["metadatas"][0])
                ]
            except Exception:
                pass  # fall through to keyword

        terms = {t for t in re.findall(r"\w+", question.lower()) if len(t) > 3}
        scored = []
        for chunk in self._chunks:
            lowered = chunk["text"].lower()
            score = sum(lowered.count(term) for term in terms)
            if score:
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"text": c["text"], "url": c["url"], "title": c["title"]}
            for _, c in scored[:n_results]
        ]


# --------------------------------------------------------------------------- #
# Disk output
# --------------------------------------------------------------------------- #

def save_article(title: str, markdown: str, output_dir: str = "outputs") -> str:
    """Write the finished article to disk and return the path."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "article"
    filename = f"{datetime.now():%Y%m%d-%H%M%S}-{slug}.md"
    path = Path(output_dir) / filename
    path.write_text(markdown, encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- #
# @tool wrappers for the conversational agent
# --------------------------------------------------------------------------- #

@tool
def search_the_web(query: str, max_results: int = 5) -> str:
    """Search the web for current information on a topic.

    args:
        query (str): What to search for
        max_results (int): How many results to return (default 5)
    """
    results = web_search(query, max_results=max_results)
    if not results:
        return "No results found."
    return "\n\n".join(
        f"[{i + 1}] {s.title}\nURL: {s.url}\n{s.snippet}" for i, s in enumerate(results)
    )


@tool
def read_web_page(url: str) -> str:
    """Fetch a web page and return its readable text content.

    args:
        url (str): The full URL of the page to read
    """
    source = scrape_page(url)
    if not source.scraped:
        return f"Could not read {url}: {source.scrape_error}"
    return f"Title: {source.title}\nWords: {source.word_count}\n\n{source.content[:8000]}"


@tool
def write_article_to_disk(title: str, markdown: str) -> str:
    """Save a finished article to disk as a Markdown file.

    args:
        title (str): Article title, used for the filename
        markdown (str): The full article content in Markdown
    """
    return f"Saved to {save_article(title, markdown)}"


CONVERSATIONAL_TOOLS = [search_the_web, read_web_page, write_article_to_disk]
