"""
Tool registry: the single source of truth for all 50+ NEXUS tools.

Design decisions:
─────────────────
1. Tools are registered by namespace (web, document, memory, analysis,
   export, orchestration). The registry exposes a flat list to Anthropic's
   API and a namespaced view for internal routing.

2. The model selects tools freely from the full flat list. There is NO
   conditional routing in the orchestrator ("if intent == search: call
   web.search"). The registry coherence is maintained by consistent
   input/output schemas and by the system prompt, not by hand-written
   dispatch logic.

3. Every tool carries a machine-readable `output_schema` in addition to
   Anthropic's `input_schema`. The executor validates both directions and
   records schema violations in the session trace for the eval harness.

4. Tool implementations are lazy-loaded from their namespace module to
   keep import time fast.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from nexus.core.errors import ToolNotFoundError
from nexus.core.logging import get_logger

log = get_logger(__name__)

# Type alias for a tool handler
ToolHandler = Callable[..., Coroutine[Any, Any, Any]]


@dataclass
class ToolSpec:
    """Full specification for one registered tool."""

    name: str                           # e.g. "web.search"
    namespace: str                      # e.g. "web"
    description: str
    input_schema: dict[str, Any]        # JSON Schema for tool inputs
    output_schema: dict[str, Any]       # JSON Schema for tool outputs (internal)
    handler_module: str                 # dotted path to handler module
    handler_fn: str                     # function name inside that module
    timeout_seconds: float = 30.0
    rate_limiter: str | None = None     # name of the rate limiter to acquire
    _resolved_handler: ToolHandler | None = field(default=None, repr=False, compare=False)

    def to_anthropic_spec(self) -> dict[str, Any]:
        """Return the dict that goes into the Anthropic `tools` parameter."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    async def call(self, **kwargs: Any) -> Any:
        if self._resolved_handler is None:
            mod = importlib.import_module(self.handler_module)
            self._resolved_handler = getattr(mod, self.handler_fn)
        return await self._resolved_handler(**kwargs)


class ToolRegistry:
    """Central registry. Instantiated once; passed to every agent."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool {spec.name!r} already registered")
        self._tools[spec.name] = spec
        log.debug("tool.registered", name=spec.name, namespace=spec.namespace)

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ToolNotFoundError(f"Tool {name!r} not found in registry")
        return self._tools[name]

    def all_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """Return the full tool list for the Anthropic messages API."""
        return [spec.to_anthropic_spec() for spec in self._tools.values()]

    def by_namespace(self) -> dict[str, list[ToolSpec]]:
        ns: dict[str, list[ToolSpec]] = {}
        for spec in self._tools.values():
            ns.setdefault(spec.namespace, []).append(spec)
        return ns

    def summary(self) -> dict[str, Any]:
        ns = self.by_namespace()
        return {
            "total_tools": len(self._tools),
            "namespaces": {k: len(v) for k, v in ns.items()},
        }

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools


# ─────────────────────────────────────────────────────────────────────────────
# Tool definitions
# ─────────────────────────────────────────────────────────────────────────────
# Every tool is defined here so the registry is the single source of truth.
# Handler implementations live in nexus/tools/<namespace>/<module>.py.

_TOOL_DEFINITIONS: list[dict[str, Any]] = [

    # ── web namespace (12 tools) ──────────────────────────────────────────────
    {
        "name": "web.search",
        "namespace": "web",
        "description": (
            "Search the web for information. Returns a list of results with "
            "title, url, snippet, and relevance score. Use this as the primary "
            "entry point for any information retrieval task."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"},
                "max_results": {"type": "integer", "default": 10, "minimum": 1, "maximum": 20},
                "date_restrict": {
                    "type": "string",
                    "description": "Restrict to recent results: 'd7' (week), 'm1' (month), 'y1' (year)",
                    "enum": ["d1", "d7", "m1", "m3", "y1"],
                },
                "site_restrict": {
                    "type": "string",
                    "description": "Restrict to a domain, e.g. 'reuters.com'",
                },
            },
            "required": ["query"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "url": {"type": "string"},
                            "snippet": {"type": "string"},
                            "score": {"type": "number"},
                        },
                    },
                },
                "total_found": {"type": "integer"},
                "query": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.web.search",
        "handler_fn": "web_search",
        "rate_limiter": "search",
        "timeout_seconds": 15.0,
    },
    {
        "name": "web.fetch",
        "namespace": "web",
        "description": (
            "Fetch the full text content of a URL. Returns cleaned markdown text, "
            "metadata (title, author, publish date), and a list of extracted links. "
            "Consumes url from web.search results."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to fetch"},
                "max_chars": {
                    "type": "integer",
                    "default": 20000,
                    "description": "Truncate extracted text to this many characters",
                },
                "extract_links": {"type": "boolean", "default": False},
            },
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "title": {"type": "string"},
                "text": {"type": "string"},
                "author": {"type": "string"},
                "published_date": {"type": "string"},
                "links": {"type": "array", "items": {"type": "string"}},
                "word_count": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "web_fetch",
        "rate_limiter": "scrape",
        "timeout_seconds": 20.0,
    },
    {
        "name": "web.search_news",
        "namespace": "web",
        "description": "Search specifically for recent news articles. Returns articles with publication dates.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 10},
                "from_date": {"type": "string", "description": "ISO date string YYYY-MM-DD"},
                "language": {"type": "string", "default": "en"},
            },
            "required": ["query"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "articles": {"type": "array"},
                "query": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.web.search",
        "handler_fn": "search_news",
        "rate_limiter": "search",
        "timeout_seconds": 15.0,
    },
    {
        "name": "web.search_academic",
        "namespace": "web",
        "description": "Search academic papers via Semantic Scholar or similar. Returns paper metadata with abstracts.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 5},
                "year_from": {"type": "integer"},
                "fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Filter by research fields",
                },
            },
            "required": ["query"],
        },
        "output_schema": {"type": "object", "properties": {"papers": {"type": "array"}}},
        "handler_module": "nexus.tools.web.academic",
        "handler_fn": "search_academic",
        "rate_limiter": "search",
        "timeout_seconds": 20.0,
    },
    {
        "name": "web.fetch_pdf",
        "namespace": "web",
        "description": "Download and extract text from a PDF at a given URL. Returns structured text by page.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_pages": {"type": "integer", "default": 30},
            },
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "page_count": {"type": "integer"},
                "metadata": {"type": "object"},
            },
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "fetch_pdf",
        "rate_limiter": "scrape",
        "timeout_seconds": 45.0,
    },
    {
        "name": "web.extract_structured",
        "namespace": "web",
        "description": (
            "Extract structured data (tables, lists, key-value pairs) from a URL. "
            "Useful for financial data pages, comparison tables, etc."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "extraction_hint": {
                    "type": "string",
                    "description": "Describe what to extract, e.g. 'quarterly revenue table'",
                },
            },
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "tables": {"type": "array"},
                "lists": {"type": "array"},
                "kv_pairs": {"type": "object"},
            },
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "extract_structured",
        "rate_limiter": "scrape",
        "timeout_seconds": 25.0,
    },
    {
        "name": "web.resolve_redirects",
        "namespace": "web",
        "description": "Follow redirect chains to resolve a URL to its canonical final destination.",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"final_url": {"type": "string"}, "hops": {"type": "integer"}},
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "resolve_redirects",
        "rate_limiter": "scrape",
        "timeout_seconds": 10.0,
    },
    {
        "name": "web.check_availability",
        "namespace": "web",
        "description": "Check whether a URL returns a 2xx response (HEAD request). Does not fetch content.",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "available": {"type": "boolean"},
                "status_code": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "check_availability",
        "rate_limiter": "scrape",
        "timeout_seconds": 8.0,
    },
    {
        "name": "web.extract_entities",
        "namespace": "web",
        "description": "Extract named entities (companies, people, dates, amounts) from a fetched web page.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "entity_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "e.g. ['ORG', 'PERSON', 'MONEY', 'DATE']",
                },
            },
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"entities": {"type": "object"}},
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "extract_entities",
        "rate_limiter": "scrape",
        "timeout_seconds": 25.0,
    },
    {
        "name": "web.screenshot",
        "namespace": "web",
        "description": "Capture a screenshot of a URL and save it as an artifact. Returns artifact_id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "viewport_width": {"type": "integer", "default": 1280},
            },
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}, "path": {"type": "string"}},
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "take_screenshot",
        "rate_limiter": "scrape",
        "timeout_seconds": 30.0,
    },
    {
        "name": "web.sitemap_crawl",
        "namespace": "web",
        "description": "Fetch and parse a site's sitemap.xml to discover indexable URLs.",
        "input_schema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string", "description": "Domain name, e.g. 'example.com'"},
                "max_urls": {"type": "integer", "default": 50},
            },
            "required": ["domain"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"urls": {"type": "array", "items": {"type": "string"}}},
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "crawl_sitemap",
        "rate_limiter": "scrape",
        "timeout_seconds": 20.0,
    },
    {
        "name": "web.rss_fetch",
        "namespace": "web",
        "description": "Fetch and parse an RSS or Atom feed. Returns list of entries with title, link, summary, date.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_entries": {"type": "integer", "default": 20},
            },
            "required": ["url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"entries": {"type": "array"}, "feed_title": {"type": "string"}},
        },
        "handler_module": "nexus.tools.web.fetch",
        "handler_fn": "fetch_rss",
        "rate_limiter": "scrape",
        "timeout_seconds": 15.0,
    },

    # ── document namespace (10 tools) ─────────────────────────────────────────
    {
        "name": "document.chunk",
        "namespace": "document",
        "description": (
            "Split a long text document into overlapping chunks suitable for "
            "embedding or further analysis. Consumes text output from web.fetch."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "chunk_size": {"type": "integer", "default": 1000, "description": "Tokens per chunk"},
                "overlap": {"type": "integer", "default": 100, "description": "Overlap tokens"},
                "source_url": {"type": "string"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "chunks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "chunk_id": {"type": "string"},
                            "text": {"type": "string"},
                            "token_count": {"type": "integer"},
                            "source_url": {"type": "string"},
                        },
                    },
                },
                "total_chunks": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.document.chunker",
        "handler_fn": "chunk_document",
        "timeout_seconds": 5.0,
    },
    {
        "name": "document.summarise",
        "namespace": "document",
        "description": (
            "Summarise a document or chunk to a target length. "
            "Consumes text from web.fetch or document.chunk outputs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "target_length": {
                    "type": "string",
                    "enum": ["one_sentence", "one_paragraph", "bullet_points", "detailed"],
                    "default": "bullet_points",
                },
                "focus": {"type": "string", "description": "Aspect to focus summary on"},
                "source_url": {"type": "string"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "key_points": {"type": "array", "items": {"type": "string"}},
                "word_count": {"type": "integer"},
                "source_url": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.document.summariser",
        "handler_fn": "summarise_document",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "document.extract_claims",
        "namespace": "document",
        "description": "Extract factual claims from a document, each with a confidence score and supporting quote.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "claim_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "e.g. ['financial', 'regulatory', 'market_share']",
                },
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "confidence": {"type": "number"},
                            "quote": {"type": "string"},
                            "claim_type": {"type": "string"},
                        },
                    },
                }
            },
        },
        "handler_module": "nexus.tools.document.extractor",
        "handler_fn": "extract_claims",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "document.translate",
        "namespace": "document",
        "description": "Translate document text to English if it is in another language.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "source_language": {"type": "string", "description": "ISO 639-1 code or 'auto'"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "translated_text": {"type": "string"},
                "detected_language": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.document.translate",
        "handler_fn": "translate_document",
        "rate_limiter": "anthropic",
        "timeout_seconds": 60.0,
    },
    {
        "name": "document.compare",
        "namespace": "document",
        "description": "Compare two documents and return an analysis of their agreements, contradictions, and unique information.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text_a": {"type": "string"},
                "text_b": {"type": "string"},
                "comparison_dimensions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "e.g. ['factual_claims', 'tone', 'data_points']",
                },
                "source_url_a": {"type": "string"},
                "source_url_b": {"type": "string"},
            },
            "required": ["text_a", "text_b"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "agreements": {"type": "array"},
                "contradictions": {"type": "array"},
                "unique_to_a": {"type": "array"},
                "unique_to_b": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.document.compare",
        "handler_fn": "compare_documents",
        "rate_limiter": "anthropic",
        "timeout_seconds": 60.0,
    },
    {
        "name": "document.score_relevance",
        "namespace": "document",
        "description": "Score how relevant a document is to the research question. Returns 0-1 relevance score.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "research_question": {"type": "string"},
            },
            "required": ["text", "research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "relevance_score": {"type": "number"},
                "reasoning": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.document.scorer",
        "handler_fn": "score_relevance",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "document.extract_timeline",
        "namespace": "document",
        "description": "Extract a chronological timeline of events from a document.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "entity_filter": {"type": "string", "description": "Focus on events involving this entity"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "events": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "date": {"type": "string"},
                            "event": {"type": "string"},
                            "source_quote": {"type": "string"},
                        },
                    },
                }
            },
        },
        "handler_module": "nexus.tools.document.extractor",
        "handler_fn": "extract_timeline",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "document.detect_sentiment",
        "namespace": "document",
        "description": "Detect sentiment (positive/negative/neutral) and emotional tone of a document.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "granularity": {"type": "string", "enum": ["document", "paragraph", "sentence"], "default": "document"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "overall_sentiment": {"type": "string"},
                "sentiment_score": {"type": "number"},
                "tone_labels": {"type": "array", "items": {"type": "string"}},
            },
        },
        "handler_module": "nexus.tools.document.sentiment",
        "handler_fn": "detect_sentiment",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "document.extract_numbers",
        "namespace": "document",
        "description": "Extract all numerical data points (statistics, percentages, financial figures) from a document.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "number_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "e.g. ['percentage', 'currency', 'count', 'ratio']",
                },
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "numbers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "value": {"type": "number"},
                            "unit": {"type": "string"},
                            "context": {"type": "string"},
                            "number_type": {"type": "string"},
                        },
                    },
                }
            },
        },
        "handler_module": "nexus.tools.document.extractor",
        "handler_fn": "extract_numbers",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "document.generate_questions",
        "namespace": "document",
        "description": "Generate follow-up research questions from a document's content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "research_question": {"type": "string"},
                "num_questions": {"type": "integer", "default": 5},
            },
            "required": ["text", "research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "questions": {"type": "array", "items": {"type": "string"}},
            },
        },
        "handler_module": "nexus.tools.document.extractor",
        "handler_fn": "generate_questions",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },

    # ── memory namespace (10 tools) ───────────────────────────────────────────
    {
        "name": "memory.store",
        "namespace": "memory",
        "description": "Store a research finding, fact, or note in the session memory. Returns a memory_id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "memory_type": {
                    "type": "string",
                    "enum": ["finding", "fact", "hypothesis", "source", "contradiction", "todo"],
                    "default": "finding",
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "source_url": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["content"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "stored_at": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "memory_store",
        "timeout_seconds": 2.0,
    },
    {
        "name": "memory.retrieve",
        "namespace": "memory",
        "description": "Retrieve memories by semantic similarity or exact tag/type filter.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Semantic search query"},
                "memory_types": {"type": "array", "items": {"type": "string"}},
                "tags": {"type": "array", "items": {"type": "string"}},
                "max_results": {"type": "integer", "default": 10},
                "min_confidence": {"type": "number", "default": 0.0},
            },
            "required": ["query"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "memories": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "memory_id": {"type": "string"},
                            "content": {"type": "string"},
                            "memory_type": {"type": "string"},
                            "tags": {"type": "array"},
                            "confidence": {"type": "number"},
                            "source_url": {"type": "string"},
                        },
                    },
                }
            },
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "memory_retrieve",
        "timeout_seconds": 3.0,
    },
    {
        "name": "memory.update",
        "namespace": "memory",
        "description": "Update an existing memory entry (e.g. revise confidence after fact-checking).",
        "input_schema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "content": {"type": "string"},
                "confidence": {"type": "number"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["memory_id"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"success": {"type": "boolean"}, "memory_id": {"type": "string"}},
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "memory_update",
        "timeout_seconds": 2.0,
    },
    {
        "name": "memory.delete",
        "namespace": "memory",
        "description": "Delete a memory entry by id. Use when a finding is found to be incorrect.",
        "input_schema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"deleted": {"type": "boolean"}},
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "memory_delete",
        "timeout_seconds": 2.0,
    },
    {
        "name": "memory.list_all",
        "namespace": "memory",
        "description": "List all memories in the current session with optional filtering.",
        "input_schema": {
            "type": "object",
            "properties": {
                "memory_type": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "sort_by": {"type": "string", "enum": ["confidence", "recency"], "default": "recency"},
            },
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "memories": {"type": "array"},
                "total": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "memory_list_all",
        "timeout_seconds": 2.0,
    },
    {
        "name": "memory.create_hypothesis",
        "namespace": "memory",
        "description": "Record a research hypothesis to be tested during the session.",
        "input_schema": {
            "type": "object",
            "properties": {
                "hypothesis": {"type": "string"},
                "supporting_evidence": {"type": "array", "items": {"type": "string"}},
                "contradicting_evidence": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["hypothesis"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"hypothesis_id": {"type": "string"}},
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "create_hypothesis",
        "timeout_seconds": 2.0,
    },
    {
        "name": "memory.get_contradictions",
        "namespace": "memory",
        "description": "Return all stored findings that contradict each other.",
        "input_schema": {"type": "object", "properties": {}},
        "output_schema": {
            "type": "object",
            "properties": {
                "contradictions": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "get_contradictions",
        "timeout_seconds": 3.0,
    },
    {
        "name": "memory.build_knowledge_graph",
        "namespace": "memory",
        "description": "Build a simple entity-relation graph from all stored memories.",
        "input_schema": {"type": "object", "properties": {}},
        "output_schema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array"},
                "edges": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.memory.graph",
        "handler_fn": "build_knowledge_graph",
        "timeout_seconds": 10.0,
    },
    {
        "name": "memory.export_session",
        "namespace": "memory",
        "description": "Export all session memories as a structured JSON artifact.",
        "input_schema": {
            "type": "object",
            "properties": {"include_metadata": {"type": "boolean", "default": True}},
        },
        "output_schema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}, "path": {"type": "string"}},
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "export_session_memories",
        "timeout_seconds": 5.0,
    },
    {
        "name": "memory.search_by_source",
        "namespace": "memory",
        "description": "Retrieve all memories associated with a specific source URL.",
        "input_schema": {
            "type": "object",
            "properties": {"source_url": {"type": "string"}},
            "required": ["source_url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"memories": {"type": "array"}},
        },
        "handler_module": "nexus.tools.memory.store",
        "handler_fn": "search_by_source",
        "timeout_seconds": 2.0,
    },

    # ── analysis namespace (10 tools) ─────────────────────────────────────────
    {
        "name": "analysis.synthesise",
        "namespace": "analysis",
        "description": (
            "Synthesise multiple research findings into a coherent narrative. "
            "Consumes memory.retrieve output or a list of finding strings."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "findings": {"type": "array", "items": {"type": "string"}},
                "research_question": {"type": "string"},
                "synthesis_style": {
                    "type": "string",
                    "enum": ["narrative", "structured", "executive_summary"],
                    "default": "structured",
                },
            },
            "required": ["findings", "research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "synthesis": {"type": "string"},
                "confidence_level": {"type": "string"},
                "evidence_gaps": {"type": "array", "items": {"type": "string"}},
            },
        },
        "handler_module": "nexus.tools.analysis.synthesiser",
        "handler_fn": "synthesise_findings",
        "rate_limiter": "anthropic",
        "timeout_seconds": 90.0,
    },
    {
        "name": "analysis.fact_check",
        "namespace": "analysis",
        "description": "Verify a specific claim against stored memories and provide a verdict with evidence.",
        "input_schema": {
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "search_if_unknown": {"type": "boolean", "default": True},
            },
            "required": ["claim"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["supported", "contradicted", "unverified", "partially_supported"]},
                "confidence": {"type": "number"},
                "evidence": {"type": "array"},
                "explanation": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.analysis.fact_checker",
        "handler_fn": "fact_check_claim",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "analysis.identify_gaps",
        "namespace": "analysis",
        "description": "Identify gaps in the research coverage relative to the research question.",
        "input_schema": {
            "type": "object",
            "properties": {
                "research_question": {"type": "string"},
                "covered_topics": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "gaps": {"type": "array", "items": {"type": "string"}},
                "priority_gaps": {"type": "array", "items": {"type": "string"}},
            },
        },
        "handler_module": "nexus.tools.analysis.planner",
        "handler_fn": "identify_gaps",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "analysis.cross_reference",
        "namespace": "analysis",
        "description": "Cross-reference a finding against all stored memories to find confirming or conflicting evidence.",
        "input_schema": {
            "type": "object",
            "properties": {
                "finding": {"type": "string"},
                "cross_reference_type": {
                    "type": "string",
                    "enum": ["confirm", "contradict", "extend"],
                    "default": "confirm",
                },
            },
            "required": ["finding"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "matches": {"type": "array"},
                "confidence": {"type": "number"},
            },
        },
        "handler_module": "nexus.tools.analysis.cross_reference",
        "handler_fn": "cross_reference_finding",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "analysis.trend_detect",
        "namespace": "analysis",
        "description": "Detect trends from a time-series of numerical data points or text entries.",
        "input_schema": {
            "type": "object",
            "properties": {
                "data_points": {"type": "array"},
                "time_field": {"type": "string"},
                "value_field": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["data_points"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "trend_direction": {"type": "string"},
                "trend_strength": {"type": "number"},
                "key_inflection_points": {"type": "array"},
                "summary": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.analysis.trend",
        "handler_fn": "detect_trend",
        "timeout_seconds": 15.0,
    },
    {
        "name": "analysis.competitive_map",
        "namespace": "analysis",
        "description": "Build a competitive landscape map from a list of companies/entities and their attributes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "entities": {"type": "array", "items": {"type": "object"}},
                "dimensions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["entities", "dimensions"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "landscape": {"type": "object"},
                "leaders": {"type": "array"},
                "insights": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.analysis.competitive",
        "handler_fn": "build_competitive_map",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "analysis.risk_assess",
        "namespace": "analysis",
        "description": "Assess risks in a given topic/domain from the research findings.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "risk_categories": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["topic"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "risks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "risk": {"type": "string"},
                            "severity": {"type": "string"},
                            "likelihood": {"type": "string"},
                            "mitigation": {"type": "string"},
                        },
                    },
                }
            },
        },
        "handler_module": "nexus.tools.analysis.risk",
        "handler_fn": "assess_risks",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "analysis.generate_outline",
        "namespace": "analysis",
        "description": "Generate a structured report outline from accumulated research findings.",
        "input_schema": {
            "type": "object",
            "properties": {
                "research_question": {"type": "string"},
                "report_type": {
                    "type": "string",
                    "enum": ["analytical", "investigative", "market_overview", "technical"],
                    "default": "analytical",
                },
            },
            "required": ["research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "sections": {"type": "array"},
                "estimated_length": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.analysis.planner",
        "handler_fn": "generate_outline",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "analysis.bias_detect",
        "namespace": "analysis",
        "description": "Detect potential bias in the research sources or findings.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sources": {"type": "array", "items": {"type": "string"}},
                "findings": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["findings"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "bias_indicators": {"type": "array"},
                "source_diversity_score": {"type": "number"},
                "recommendations": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.analysis.bias",
        "handler_fn": "detect_bias",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "analysis.score_completeness",
        "namespace": "analysis",
        "description": "Score how complete the research is relative to the research question on a 0-100 scale.",
        "input_schema": {
            "type": "object",
            "properties": {
                "research_question": {"type": "string"},
                "sub_questions_answered": {"type": "array", "items": {"type": "string"}},
                "sub_questions_unanswered": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "completeness_score": {"type": "integer"},
                "explanation": {"type": "string"},
                "next_steps": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.analysis.planner",
        "handler_fn": "score_completeness",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },

    # ── export namespace (8 tools) ────────────────────────────────────────────
    {
        "name": "export.write_report",
        "namespace": "export",
        "description": (
            "Write the final research report to disk as a markdown file. "
            "Consumes analysis.synthesise output."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "synthesis": {"type": "string"},
                "sections": {"type": "array"},
                "citations": {"type": "array"},
                "research_question": {"type": "string"},
                "filename": {"type": "string"},
            },
            "required": ["title", "synthesis", "research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "path": {"type": "string"},
                "word_count": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.export.writer",
        "handler_fn": "write_report",
        "timeout_seconds": 10.0,
    },
    {
        "name": "export.write_json",
        "namespace": "export",
        "description": "Persist a structured data object to disk as a JSON artifact.",
        "input_schema": {
            "type": "object",
            "properties": {
                "data": {"type": "object"},
                "filename": {"type": "string"},
            },
            "required": ["data"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}, "path": {"type": "string"}},
        },
        "handler_module": "nexus.tools.export.writer",
        "handler_fn": "write_json",
        "timeout_seconds": 5.0,
    },
    {
        "name": "export.write_csv",
        "namespace": "export",
        "description": "Write tabular data (list of dicts) to a CSV file artifact.",
        "input_schema": {
            "type": "object",
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "filename": {"type": "string"},
                "headers": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["rows"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "path": {"type": "string"},
                "row_count": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.export.writer",
        "handler_fn": "write_csv",
        "timeout_seconds": 5.0,
    },
    {
        "name": "export.generate_citations",
        "namespace": "export",
        "description": "Generate formatted citations for all sources used in the research.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sources": {"type": "array", "items": {"type": "object"}},
                "citation_style": {
                    "type": "string",
                    "enum": ["apa", "mla", "chicago", "inline"],
                    "default": "inline",
                },
            },
            "required": ["sources"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "citations": {"type": "array", "items": {"type": "string"}},
                "bibliography": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.export.citations",
        "handler_fn": "generate_citations",
        "timeout_seconds": 10.0,
    },
    {
        "name": "export.render_html",
        "namespace": "export",
        "description": "Render the research report as a styled HTML file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "markdown_path": {"type": "string"},
                "title": {"type": "string"},
            },
            "required": ["markdown_path"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}, "path": {"type": "string"}},
        },
        "handler_module": "nexus.tools.export.renderer",
        "handler_fn": "render_html",
        "timeout_seconds": 10.0,
    },
    {
        "name": "export.build_executive_brief",
        "namespace": "export",
        "description": "Condense the full report into a one-page executive brief.",
        "input_schema": {
            "type": "object",
            "properties": {
                "report_path": {"type": "string"},
                "max_words": {"type": "integer", "default": 500},
            },
            "required": ["report_path"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"brief": {"type": "string"}, "artifact_id": {"type": "string"}},
        },
        "handler_module": "nexus.tools.export.writer",
        "handler_fn": "build_executive_brief",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "export.create_source_index",
        "namespace": "export",
        "description": "Create a searchable index of all sources used in the research session.",
        "input_schema": {"type": "object", "properties": {}},
        "output_schema": {
            "type": "object",
            "properties": {
                "index": {"type": "array"},
                "artifact_id": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.export.writer",
        "handler_fn": "create_source_index",
        "timeout_seconds": 5.0,
    },
    {
        "name": "export.email_draft",
        "namespace": "export",
        "description": "Draft an email summary of the research findings.",
        "input_schema": {
            "type": "object",
            "properties": {
                "recipient": {"type": "string"},
                "report_path": {"type": "string"},
                "context": {"type": "string"},
            },
            "required": ["report_path"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"subject": {"type": "string"}, "body": {"type": "string"}},
        },
        "handler_module": "nexus.tools.export.writer",
        "handler_fn": "draft_email",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },

    # ── orchestration namespace (10 tools) ────────────────────────────────────
    {
        "name": "orchestration.spawn_subagent",
        "namespace": "orchestration",
        "description": (
            "Spawn an isolated subagent with a scoped tool set to execute a "
            "focused sub-task. The subagent runs in a separate context with no "
            "access to the parent's conversation history. Returns a structured "
            "SubagentResult. This is the primary tool for parallelising research."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Specific task for the subagent"},
                "allowed_tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names the subagent is allowed to use",
                },
                "context": {
                    "type": "object",
                    "description": "Structured context passed to subagent (not conversation history)",
                },
                "max_tool_calls": {"type": "integer", "default": 15},
                "timeout_seconds": {"type": "number", "default": 120.0},
            },
            "required": ["task", "allowed_tools"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "subagent_id": {"type": "string"},
                "task": {"type": "string"},
                "result": {"type": "object"},
                "tool_calls_made": {"type": "integer"},
                "success": {"type": "boolean"},
                "error": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.orchestration.subagent",
        "handler_fn": "spawn_subagent",
        "rate_limiter": "anthropic",
        "timeout_seconds": 180.0,
    },
    {
        "name": "orchestration.decompose_question",
        "namespace": "orchestration",
        "description": "Decompose a complex research question into a prioritised list of sub-questions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "research_question": {"type": "string"},
                "depth": {
                    "type": "string",
                    "enum": ["shallow", "medium", "deep"],
                    "default": "medium",
                },
                "domain_hints": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "sub_questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "priority": {"type": "integer"},
                            "reasoning": {"type": "string"},
                        },
                    },
                },
                "research_plan": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.orchestration.planner",
        "handler_fn": "decompose_question",
        "rate_limiter": "anthropic",
        "timeout_seconds": 45.0,
    },
    {
        "name": "orchestration.plan_research",
        "namespace": "orchestration",
        "description": "Create a detailed research plan with tool call sequence for answering a research question.",
        "input_schema": {
            "type": "object",
            "properties": {
                "research_question": {"type": "string"},
                "available_tools": {"type": "array", "items": {"type": "string"}},
                "constraints": {"type": "object"},
            },
            "required": ["research_question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "plan_id": {"type": "string"},
                "steps": {"type": "array"},
                "estimated_tool_calls": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.orchestration.planner",
        "handler_fn": "plan_research",
        "rate_limiter": "anthropic",
        "timeout_seconds": 60.0,
    },
    {
        "name": "orchestration.evaluate_plan",
        "namespace": "orchestration",
        "description": "Evaluate how well the current research plan is progressing and suggest adjustments.",
        "input_schema": {
            "type": "object",
            "properties": {
                "plan_id": {"type": "string"},
                "completed_steps": {"type": "array"},
                "current_findings": {"type": "array"},
            },
            "required": ["plan_id"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "on_track": {"type": "boolean"},
                "progress_pct": {"type": "integer"},
                "recommended_adjustments": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.orchestration.planner",
        "handler_fn": "evaluate_plan",
        "rate_limiter": "anthropic",
        "timeout_seconds": 30.0,
    },
    {
        "name": "orchestration.spawn_fact_checker",
        "namespace": "orchestration",
        "description": "Spawn a specialised fact-checking subagent to verify a list of claims.",
        "input_schema": {
            "type": "object",
            "properties": {
                "claims": {"type": "array", "items": {"type": "string"}},
                "domain": {"type": "string"},
            },
            "required": ["claims"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "verified_claims": {"type": "array"},
                "false_claims": {"type": "array"},
                "unverifiable_claims": {"type": "array"},
            },
        },
        "handler_module": "nexus.tools.orchestration.subagent",
        "handler_fn": "spawn_fact_checker",
        "rate_limiter": "anthropic",
        "timeout_seconds": 180.0,
    },
    {
        "name": "orchestration.spawn_deep_diver",
        "namespace": "orchestration",
        "description": "Spawn a subagent to do deep investigation of a single topic with up to 10 web fetches.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "seed_urls": {"type": "array", "items": {"type": "string"}},
                "depth": {"type": "integer", "default": 3, "minimum": 1, "maximum": 5},
            },
            "required": ["topic"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "findings": {"type": "array"},
                "sources": {"type": "array"},
                "summary": {"type": "string"},
            },
        },
        "handler_module": "nexus.tools.orchestration.subagent",
        "handler_fn": "spawn_deep_diver",
        "rate_limiter": "anthropic",
        "timeout_seconds": 240.0,
    },
    {
        "name": "orchestration.merge_results",
        "namespace": "orchestration",
        "description": "Merge results from multiple subagent executions into a unified findings set.",
        "input_schema": {
            "type": "object",
            "properties": {
                "subagent_results": {"type": "array"},
                "dedup_strategy": {
                    "type": "string",
                    "enum": ["exact", "semantic", "none"],
                    "default": "semantic",
                },
            },
            "required": ["subagent_results"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "merged_findings": {"type": "array"},
                "conflicts": {"type": "array"},
                "source_map": {"type": "object"},
            },
        },
        "handler_module": "nexus.tools.orchestration.planner",
        "handler_fn": "merge_results",
        "rate_limiter": "anthropic",
        "timeout_seconds": 60.0,
    },
    {
        "name": "orchestration.session_status",
        "namespace": "orchestration",
        "description": "Return the current session status: tool calls made, context utilisation, time elapsed.",
        "input_schema": {"type": "object", "properties": {}},
        "output_schema": {
            "type": "object",
            "properties": {
                "tool_calls_made": {"type": "integer"},
                "tool_calls_remaining": {"type": "integer"},
                "context_utilisation": {"type": "number"},
                "elapsed_seconds": {"type": "number"},
                "memories_stored": {"type": "integer"},
            },
        },
        "handler_module": "nexus.tools.orchestration.session",
        "handler_fn": "get_session_status",
        "timeout_seconds": 2.0,
    },
    {
        "name": "orchestration.checkpoint",
        "namespace": "orchestration",
        "description": "Save a research checkpoint to disk. Allows resumption if interrupted.",
        "input_schema": {
            "type": "object",
            "properties": {
                "checkpoint_name": {"type": "string"},
                "notes": {"type": "string"},
            },
        },
        "output_schema": {
            "type": "object",
            "properties": {"checkpoint_id": {"type": "string"}, "path": {"type": "string"}},
        },
        "handler_module": "nexus.tools.orchestration.session",
        "handler_fn": "save_checkpoint",
        "timeout_seconds": 5.0,
    },
    {
        "name": "orchestration.request_human_input",
        "namespace": "orchestration",
        "description": (
            "Pause execution and request clarification or a decision from the human. "
            "Returns the human's response when the session resumes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of valid choices to present",
                },
                "context": {"type": "string"},
            },
            "required": ["question"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"response": {"type": "string"}, "option_chosen": {"type": "string"}},
        },
        "handler_module": "nexus.tools.orchestration.session",
        "handler_fn": "request_human_input",
        "timeout_seconds": 300.0,
    },
    # ── Additional orchestration tools ────────────────────────────────────────
    {
        "name": "orchestration.spawn_parallel",
        "namespace": "orchestration",
        "description": (
            "Spawn multiple subagents in PARALLEL using asyncio.gather. "
            "Each sub-question gets its own isolated subagent. "
            "Up to 3 concurrent subagents by default. Use when sub-questions "
            "are independent and can be investigated simultaneously. "
            "Returns merged findings from all subagents."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sub_questions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of independent sub-questions to research in parallel",
                },
                "allowed_tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names each subagent may use",
                },
                "max_concurrent": {
                    "type": "integer",
                    "default": 3,
                    "description": "Max simultaneous subagents",
                },
            },
            "required": ["sub_questions"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "task_count": {"type": "integer"},
                "succeeded": {"type": "integer"},
                "merged_findings": {"type": "array"},
                "all_sources": {"type": "array"},
                "elapsed_seconds": {"type": "number"},
            },
        },
        "handler_module": "nexus.agents.parallel",
        "handler_fn": "spawn_parallel_research",
        "rate_limiter": "anthropic",
        "timeout_seconds": 300.0,
    },
]

def build_registry() -> ToolRegistry:
    """Instantiate and populate the global tool registry."""
    registry = ToolRegistry()
    for defn in _TOOL_DEFINITIONS:
        spec = ToolSpec(
            name=defn["name"],
            namespace=defn["namespace"],
            description=defn["description"],
            input_schema=defn["input_schema"],
            output_schema=defn["output_schema"],
            handler_module=defn["handler_module"],
            handler_fn=defn["handler_fn"],
            timeout_seconds=defn.get("timeout_seconds", 30.0),
            rate_limiter=defn.get("rate_limiter"),
        )
        registry.register(spec)

    summary = registry.summary()
    log.info(
        "registry.built",
        total=summary["total_tools"],
        namespaces=summary["namespaces"],
    )
    return registry


# Singleton
_REGISTRY: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = build_registry()
    return _REGISTRY
