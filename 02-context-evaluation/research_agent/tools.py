from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from claude_agent_sdk import ToolAnnotations, create_sdk_mcp_server, tool

from .workspace import load_corpus, materialize_source, search_corpus


def _text_result(payload: Any) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
        "structuredContent": {"result": payload},
    }


def _error_result(error: Exception) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": str(error)}],
        "isError": True,
    }


def build_research_server(corpus_path: Path, workspace: Path):
    @tool(
        "search_knowledge",
        "Search the local memory-research collection and return only the most relevant cited passages.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query", "top_k"],
            "additionalProperties": False,
        },
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )
    async def search_knowledge(args: dict[str, Any]) -> dict[str, Any]:
        try:
            return _text_result(
                search_corpus(corpus_path, args["query"], args["top_k"])
            )
        except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
            return _error_result(error)

    @tool(
        "load_knowledge_corpus",
        "Return the entire local memory-research collection. Intended only for the naive baseline.",
        {},
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )
    async def load_knowledge(_: dict[str, Any]) -> dict[str, Any]:
        return _text_result(load_corpus(corpus_path))

    @tool(
        "list_knowledge_sources",
        "List source IDs, titles, publication dates, and URLs without returning full document text.",
        {},
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )
    async def list_knowledge_sources(_: dict[str, Any]) -> dict[str, Any]:
        sources = [
            {key: document[key] for key in ("source_id", "title", "url", "published")}
            for document in load_corpus(corpus_path)
        ]
        return _text_result(sources)

    @tool(
        "materialize_source",
        "Persist one full source in workspace/artifacts and return only its path, size, and preview.",
        {"source_id": str},
        annotations=ToolAnnotations(readOnlyHint=False, idempotentHint=True, openWorldHint=False),
    )
    async def save_source(args: dict[str, Any]) -> dict[str, Any]:
        try:
            return _text_result(
                materialize_source(corpus_path, workspace, args["source_id"])
            )
        except (KeyError, TypeError, ValueError) as error:
            return _error_result(error)

    return create_sdk_mcp_server(
        name="research",
        version="1.0.0",
        tools=[
            search_knowledge,
            load_knowledge,
            list_knowledge_sources,
            save_source,
        ],
    )
