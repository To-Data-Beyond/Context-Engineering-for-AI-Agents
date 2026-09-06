from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any


WORKSPACE_FILES = {
    "plan.md": """# Research Plan

## Question
{question}

## Research dimensions

## Completed areas

## Outstanding areas
""",
    "research_notes.md": """# Research Notes

Record each claim with evidence, a source URL, and any contradiction.
""",
    "sources.json": "[]\n",
    "open_questions.md": """# Open Questions

Track unresolved questions and the evidence needed to answer them.
""",
}


def initialize_workspace(root: Path, question: str) -> Path:
    workspace = root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "artifacts").mkdir(exist_ok=True)
    (workspace / "checkpoints").mkdir(exist_ok=True)

    for name, template in WORKSPACE_FILES.items():
        path = workspace / name
        if not path.exists():
            path.write_text(template.format(question=question), encoding="utf-8")
    return workspace


def load_corpus(path: Path) -> list[dict[str, Any]]:
    documents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents:
        raise ValueError("The knowledge corpus must be a non-empty JSON list.")
    return documents


def search_corpus(path: Path, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    if not query.strip():
        raise ValueError("query must not be empty")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")

    terms = re.findall(r"[A-Za-z0-9_]+", query.lower())
    if not terms:
        raise ValueError("query must contain at least one searchable term")
    match_query = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))

    documents = load_corpus(path)
    with sqlite3.connect(":memory:") as database:
        database.execute(
            "CREATE VIRTUAL TABLE documents USING fts5(source_id, title, url, published, text)"
        )
        database.executemany(
            "INSERT INTO documents VALUES (:source_id, :title, :url, :published, :text)",
            documents,
        )
        rows = database.execute(
            """
            SELECT source_id, title, url, published, text, bm25(documents) AS rank
            FROM documents
            WHERE documents MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (match_query, top_k),
        ).fetchall()

    return [
        {
            "source_id": row[0],
            "title": row[1],
            "url": row[2],
            "published": row[3],
            "text": row[4],
            "rank": row[5],
        }
        for row in rows
    ]


def safe_artifact_path(workspace: Path, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", name):
        raise ValueError(
            "artifact name must use only letters, numbers, dots, underscores, or hyphens"
        )
    artifacts = (workspace / "artifacts").resolve()
    candidate = (artifacts / name).resolve()
    if candidate.parent != artifacts:
        raise ValueError("artifact path must stay inside workspace/artifacts")
    return candidate


def materialize_source(corpus_path: Path, workspace: Path, source_id: str) -> dict[str, Any]:
    document = next(
        (item for item in load_corpus(corpus_path) if item["source_id"] == source_id),
        None,
    )
    if document is None:
        raise ValueError(f"unknown source_id: {source_id}")

    path = safe_artifact_path(workspace, f"{source_id}.txt")
    content = (
        f"Title: {document['title']}\n"
        f"URL: {document['url']}\n"
        f"Published: {document['published']}\n\n"
        f"{document['text']}\n"
    )
    path.write_text(content, encoding="utf-8")
    return {
        "path": str(path),
        "characters": len(content),
        "preview": content[:240],
    }
