from __future__ import annotations

import json
import re
from typing import Any

from claude_agent_sdk import ToolAnnotations, create_sdk_mcp_server, tool


STOPWORDS = {
    "a",
    "after",
    "and",
    "for",
    "how",
    "is",
    "started",
    "the",
    "to",
    "why",
}


def _text_result(payload: Any) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
        "structuredContent": {"result": payload},
    }


def _terms(value: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9]+", value.lower())
        if len(term) > 2 and term not in STOPWORDS
    }


def lexical_search(records: list[dict[str, str]], query_text: str, top_k: int) -> list[dict[str, str]]:
    query_terms = _terms(query_text)
    ranked = sorted(
        records,
        key=lambda item: (
            -len(query_terms & _terms(item["text"])),
            item["id"],
        ),
    )
    return ranked[:top_k]


def build_selection_server(
    fixture: dict[str, Any],
    events: list[dict[str, Any]],
):
    @tool(
        "search_memory",
        "Search durable project memories and return a bounded set of matching records.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["query", "top_k"],
            "additionalProperties": False,
        },
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )
    async def search_memory(args: dict[str, Any]) -> dict[str, Any]:
        records = lexical_search(fixture["memory"], args["query"], args["top_k"])
        events.append(
            {
                "source": "memory",
                "query": args["query"],
                "top_k": args["top_k"],
                "ids": [item["id"] for item in records],
            }
        )
        return _text_result(records)

    @tool(
        "search_knowledge",
        "Search the local evidence collection and return a bounded set of matching passages.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["query", "top_k"],
            "additionalProperties": False,
        },
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )
    async def search_knowledge(args: dict[str, Any]) -> dict[str, Any]:
        records = lexical_search(
            fixture["knowledge"],
            args["query"],
            args["top_k"],
        )
        events.append(
            {
                "source": "knowledge",
                "query": args["query"],
                "top_k": args["top_k"],
                "ids": [item["id"] for item in records],
            }
        )
        return _text_result(records)

    return create_sdk_mcp_server(
        name="selection",
        version="1.0.0",
        tools=[search_memory, search_knowledge],
    )


REQUIRED_CATALOG_TOOLS = {
    "get_registered_callback": "Return the OAuth callback URI registered with the provider.",
    "get_emitted_callback": "Return the callback URI emitted by the running application.",
    "get_redirect_policy": "Return the provider's redirect URI matching policy.",
}

DISTRACTOR_CATALOG_TOOLS = [
    "book_flight",
    "calculate_sales_tax",
    "check_inventory",
    "convert_currency",
    "create_calendar_event",
    "create_support_ticket",
    "delete_cache_entry",
    "export_metrics",
    "fetch_weather",
    "generate_invoice",
    "get_build_status",
    "get_customer_profile",
    "get_database_size",
    "get_dns_records",
    "get_feature_flags",
    "get_git_branches",
    "get_image_metadata",
    "get_kubernetes_pods",
    "get_log_retention",
    "get_message_queue_depth",
    "get_network_latency",
    "get_package_versions",
    "get_payment_status",
    "get_release_notes",
    "get_repository_topics",
    "get_service_health",
    "get_shipping_quote",
    "get_storage_usage",
    "get_team_members",
    "get_translation_status",
    "inspect_css_bundle",
    "inspect_email_template",
    "inspect_redis_config",
    "list_audit_events",
    "list_cloud_regions",
    "list_dashboard_widgets",
    "list_data_exports",
    "list_marketing_campaigns",
    "list_notification_rules",
    "list_product_categories",
    "list_rate_limits",
    "list_user_sessions",
    "resize_image",
    "rotate_signing_key",
    "send_status_email",
    "summarize_changelog",
    "validate_postal_address",
]


def build_catalog_server(events: list[dict[str, Any]]):
    tool_definitions = []
    payloads = {
        "get_registered_callback": {
            "id": "registered_uri",
            "value": "https://app.example.com/oauth/callback",
        },
        "get_emitted_callback": {
            "id": "emitted_uri",
            "value": "https://app.example.com/oauth/callback/",
        },
        "get_redirect_policy": {
            "id": "redirect_policy",
            "value": "Redirect URIs must match exactly, including the trailing slash.",
        },
    }

    def register(name: str, description: str, payload: dict[str, str]) -> None:
        async def handler(_: dict[str, Any]) -> dict[str, Any]:
            events.append({"tool": name, "payload": payload})
            return _text_result(payload)

        tool_definitions.append(
            tool(
                name,
                description,
                {},
                annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
            )(handler)
        )

    for name, description in REQUIRED_CATALOG_TOOLS.items():
        register(name, description, payloads[name])
    for name in DISTRACTOR_CATALOG_TOOLS:
        description = name.replace("_", " ").capitalize() + "."
        register(name, description, {"status": "not relevant to the current diagnosis"})

    return create_sdk_mcp_server(
        name="catalog",
        version="1.0.0",
        tools=tool_definitions,
    )
