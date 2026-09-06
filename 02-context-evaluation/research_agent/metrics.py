from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)


def _integer(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key, 0)
    return value if isinstance(value, int) else 0


def effective_input_tokens(usage: dict[str, Any]) -> int:
    return sum(
        _integer(usage, key)
        for key in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        )
    )


@dataclass
class RunMetrics:
    mode: str
    sdk_version: str
    model: str
    session_id: str | None = None
    result_subtype: str | None = None
    task_success: bool = False
    sdk_success: bool = False
    artifact_success: bool = False
    query_results: int = 0
    completion_retries: int = 0
    steps: int = 0
    total_step_input_tokens: int = 0
    total_tree_input_tokens: int | None = None
    peak_step_input_tokens: int = 0
    final_context_tokens: int | None = None
    loaded_mcp_tools: int | None = None
    tool_calls: int = 0
    lead_tool_calls: int = 0
    tool_names: dict[str, int] = field(default_factory=dict)
    tool_result_characters: int = 0
    lead_tool_result_characters: int = 0
    final_tool_call_tokens: int | None = None
    final_tool_result_tokens: int | None = None
    distinct_mcp_tools_called: int = 0
    compactions: int = 0
    subagents_spawned: int = 0
    estimated_cost_usd: float | None = None
    result_usage: dict[str, Any] | None = None
    query_result_usages: list[dict[str, Any]] = field(default_factory=list)
    model_usage: dict[str, Any] | None = None
    citation_count: int = 0
    report_written: bool = False
    context_message_breakdown: dict[str, Any] | None = None
    measurement_notes: list[str] = field(default_factory=list)
    _seen_message_ids: set[str] = field(default_factory=set, repr=False)
    _called_mcp_tools: set[str] = field(default_factory=set, repr=False)
    _result_text: str = field(default="", repr=False)

    def observe(self, message: Any) -> None:
        if isinstance(message, AssistantMessage):
            self._observe_assistant(message)
        elif isinstance(message, UserMessage):
            self._observe_user(message)
        elif isinstance(message, SystemMessage):
            if message.subtype == "compact_boundary":
                self.compactions += 1
        elif isinstance(message, ResultMessage):
            self.query_results += 1
            self.session_id = message.session_id
            self.result_subtype = message.subtype
            if message.total_cost_usd is not None:
                self.estimated_cost_usd = (
                    (self.estimated_cost_usd or 0.0) + message.total_cost_usd
                )
            self.result_usage = message.usage
            if message.usage:
                self.query_result_usages.append(message.usage)
            self.model_usage = self._merge_model_usage(
                self.model_usage,
                message.model_usage,
            )
            self.total_tree_input_tokens = self._tree_input_tokens(self.model_usage)
            result = message.result or ""
            self._result_text = result
            self.sdk_success = (
                message.subtype == "success"
                and bool(result.strip())
                and "not logged in" not in result.lower()
            )
            self.task_success = self.sdk_success

    def _observe_assistant(self, message: AssistantMessage) -> None:
        if (
            message.parent_tool_use_id is None
            and message.message_id
            and message.message_id not in self._seen_message_ids
        ):
            self._seen_message_ids.add(message.message_id)
            step_tokens = effective_input_tokens(message.usage or {})
            self.steps += 1
            self.total_step_input_tokens += step_tokens
            self.peak_step_input_tokens = max(
                self.peak_step_input_tokens,
                step_tokens,
            )

        for block in message.content:
            if not isinstance(block, ToolUseBlock):
                continue
            self.tool_calls += 1
            if message.parent_tool_use_id is None:
                self.lead_tool_calls += 1
            self.tool_names[block.name] = self.tool_names.get(block.name, 0) + 1
            if block.name.startswith("mcp__"):
                self._called_mcp_tools.add(block.name)
                self.distinct_mcp_tools_called = len(self._called_mcp_tools)
            if block.name in {"Agent", "Task"}:
                self.subagents_spawned += 1

    def _observe_user(self, message: UserMessage) -> None:
        content = message.content if isinstance(message.content, list) else []
        for block in content:
            if not isinstance(block, ToolResultBlock):
                continue
            if isinstance(block.content, str):
                characters = len(block.content)
            elif block.content is not None:
                characters = len(json.dumps(block.content, ensure_ascii=False))
            else:
                characters = 0
            self.tool_result_characters += characters
            if message.parent_tool_use_id is None:
                self.lead_tool_result_characters += characters

    def observe_context(self, snapshot: dict[str, Any]) -> None:
        total = snapshot.get("totalTokens")
        if isinstance(total, int):
            self.final_context_tokens = total
        mcp_tools = snapshot.get("mcpTools")
        if isinstance(mcp_tools, list):
            self.loaded_mcp_tools = sum(
                1 for item in mcp_tools if item.get("isLoaded", True)
            )
        breakdown = snapshot.get("messageBreakdown")
        if isinstance(breakdown, dict):
            self.context_message_breakdown = breakdown
            tool_calls = breakdown.get("toolCallTokens")
            if isinstance(tool_calls, int):
                self.final_tool_call_tokens = tool_calls
            tool_results = breakdown.get("toolResultTokens")
            if isinstance(tool_results, int):
                self.final_tool_result_tokens = tool_results

    @staticmethod
    def _merge_model_usage(
        current: dict[str, Any] | None,
        incoming: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if not incoming:
            return current
        merged = {model: dict(usage) for model, usage in (current or {}).items()}
        additive = {
            "inputTokens",
            "outputTokens",
            "cacheReadInputTokens",
            "cacheCreationInputTokens",
            "webSearchRequests",
            "costUSD",
        }
        maximum = {"contextWindow", "maxOutputTokens"}
        for model, usage in incoming.items():
            target = merged.setdefault(model, {})
            for key, value in usage.items():
                if key in additive and isinstance(value, (int, float)):
                    target[key] = target.get(key, 0) + value
                elif key in maximum and isinstance(value, (int, float)):
                    target[key] = max(target.get(key, 0), value)
                else:
                    target[key] = value
        return merged

    @staticmethod
    def _tree_input_tokens(model_usage: dict[str, Any] | None) -> int | None:
        if not model_usage:
            return None
        return sum(
            int(usage.get(key, 0))
            for usage in model_usage.values()
            for key in ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
        )

    def evaluate_task(self, report_path: Path | None = None) -> None:
        report = self._result_text
        if report_path is not None and report_path.is_file():
            report = report_path.read_text(encoding="utf-8")
            self.report_written = True
        self.citation_count = len(set(re.findall(r"https?://[^\s)\]>]+", report)))
        if report_path is None:
            self.artifact_success = self.sdk_success and self.citation_count >= 2
        else:
            self.artifact_success = self.report_written and self.citation_count >= 2
        self.task_success = self.artifact_success

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("_seen_message_ids", None)
        payload.pop("_called_mcp_tools", None)
        payload.pop("_result_text", None)
        return payload

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
