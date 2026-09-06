from __future__ import annotations

from typing import Any


def _output(schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "json_schema", "schema": schema}


def write_schema(valid_ids: list[str]) -> dict[str, Any]:
    id_array = {
        "type": "array",
        "items": {"type": "string", "enum": valid_ids},
        "uniqueItems": True,
    }
    return _output(
        {
            "type": "object",
            "properties": {
                "selected_ids": id_array,
                "rejected_ids": id_array,
            },
            "required": ["selected_ids", "rejected_ids"],
            "additionalProperties": False,
        }
    )


def selection_schema(memory_ids: list[str], knowledge_ids: list[str]) -> dict[str, Any]:
    return _output(
        {
            "type": "object",
            "properties": {
                "diagnosis": {"type": "string"},
                "memory_evidence_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": memory_ids},
                    "uniqueItems": True,
                },
                "knowledge_evidence_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": knowledge_ids},
                    "uniqueItems": True,
                },
            },
            "required": [
                "diagnosis",
                "memory_evidence_ids",
                "knowledge_evidence_ids",
            ],
            "additionalProperties": False,
        }
    )


def tool_selection_schema(tool_names: list[str]) -> dict[str, Any]:
    return _output(
        {
            "type": "object",
            "properties": {
                "root_cause": {"type": "string"},
                "tools_used": {
                    "type": "array",
                    "items": {"type": "string", "enum": tool_names},
                    "uniqueItems": True,
                },
            },
            "required": ["root_cause", "tools_used"],
            "additionalProperties": False,
        }
    )


def compression_schema(fact_ids: list[str]) -> dict[str, Any]:
    return _output(
        {
            "type": "object",
            "properties": {
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "enum": fact_ids},
                            "value": {"type": "string"},
                        },
                        "required": ["id", "value"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["facts"],
            "additionalProperties": False,
        }
    )


def stress_schema(case_ids: list[str], actions: list[str]) -> dict[str, Any]:
    return _output(
        {
            "type": "object",
            "properties": {
                "cases": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "enum": case_ids},
                            "answer": {"type": "string"},
                            "action": {"type": "string", "enum": actions},
                        },
                        "required": ["id", "answer", "action"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["cases"],
            "additionalProperties": False,
        }
    )


def ablation_schema(all_evidence_ids: list[str]) -> dict[str, Any]:
    return _output(
        {
            "type": "object",
            "properties": {
                "root_cause": {"type": "string"},
                "fix": {"type": "string"},
                "evidence_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": all_evidence_ids},
                    "uniqueItems": True,
                },
                "rejected_fix_used": {"type": "boolean"},
            },
            "required": [
                "root_cause",
                "fix",
                "evidence_ids",
                "rejected_fix_used",
            ],
            "additionalProperties": False,
        }
    )


def isolation_schema() -> dict[str, Any]:
    return _output(
        {
            "type": "object",
            "properties": {
                "finding": {"type": "string"},
                "evidence_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "uniqueItems": True,
                },
                "limitation": {"type": "string"},
            },
            "required": ["finding", "evidence_ids", "limitation"],
            "additionalProperties": False,
        }
    )
