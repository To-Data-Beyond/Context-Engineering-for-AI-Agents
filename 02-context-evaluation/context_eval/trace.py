from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from research_agent.metrics import effective_input_tokens


@dataclass
class ContextTrace:
    trial_id: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    compactions: list[dict[str, Any]] = field(default_factory=list)
    context_snapshots: list[dict[str, Any]] = field(default_factory=list)
    result_subtype: str | None = None
    session_id: str | None = None
    structured_output: Any = None
    estimated_cost_usd: float = 0.0
    model_usage: dict[str, Any] | None = None
    result_text: str = ""
    errors: list[str] = field(default_factory=list)
    _seen_steps: set[tuple[str | None, str | None]] = field(
        default_factory=set,
        repr=False,
    )
    _tool_names: dict[str, str] = field(default_factory=dict, repr=False)

    def observe(self, message: Any) -> None:
        if isinstance(message, AssistantMessage):
            self._observe_assistant(message)
        elif isinstance(message, UserMessage):
            self._observe_user(message)
        elif isinstance(message, SystemMessage):
            if message.subtype == "compact_boundary":
                self.compactions.append(dict(message.data))
        elif isinstance(message, ResultMessage):
            self.result_subtype = message.subtype
            self.session_id = message.session_id
            self.structured_output = message.structured_output
            self.estimated_cost_usd += message.total_cost_usd or 0.0
            self.model_usage = message.model_usage
            self.result_text = message.result or self.result_text

    def _observe_assistant(self, message: AssistantMessage) -> None:
        step_key = (message.parent_tool_use_id, message.message_id)
        if message.message_id and step_key not in self._seen_steps:
            self._seen_steps.add(step_key)
            self.steps.append(
                {
                    "message_id": message.message_id,
                    "scope": "lead" if message.parent_tool_use_id is None else "subagent",
                    "parent_tool_use_id": message.parent_tool_use_id,
                    "input_tokens": effective_input_tokens(message.usage or {}),
                    "output_tokens": int((message.usage or {}).get("output_tokens", 0)),
                }
            )

        for block in message.content:
            if not isinstance(block, ToolUseBlock):
                continue
            self._tool_names[block.id] = block.name
            self.tool_calls.append(
                {
                    "tool_use_id": block.id,
                    "name": block.name,
                    "input": block.input,
                    "scope": "lead" if message.parent_tool_use_id is None else "subagent",
                    "parent_tool_use_id": message.parent_tool_use_id,
                }
            )

    def _observe_user(self, message: UserMessage) -> None:
        content = message.content if isinstance(message.content, list) else []
        for block in content:
            if not isinstance(block, ToolResultBlock):
                continue
            if isinstance(block.content, str):
                characters = len(block.content)
            elif block.content is None:
                characters = 0
            else:
                characters = len(json.dumps(block.content, ensure_ascii=False))
            self.tool_results.append(
                {
                    "tool_use_id": block.tool_use_id,
                    "name": self._tool_names.get(block.tool_use_id, "unknown"),
                    "characters": characters,
                    "scope": "lead" if message.parent_tool_use_id is None else "subagent",
                    "parent_tool_use_id": message.parent_tool_use_id,
                    "is_error": block.is_error,
                }
            )

    def observe_context(self, label: str, snapshot: dict[str, Any]) -> None:
        record = dict(snapshot)
        record["label"] = label
        self.context_snapshots.append(record)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("_seen_steps", None)
        payload.pop("_tool_names", None)
        payload["lead_input_tokens"] = sum(
            step["input_tokens"] for step in self.steps if step["scope"] == "lead"
        )
        payload["subagent_input_tokens"] = sum(
            step["input_tokens"]
            for step in self.steps
            if step["scope"] == "subagent"
        )
        payload["lead_tool_result_characters"] = sum(
            result["characters"]
            for result in self.tool_results
            if result["scope"] == "lead"
        )
        payload["subagent_tool_result_characters"] = sum(
            result["characters"]
            for result in self.tool_results
            if result["scope"] == "subagent"
        )
        return payload
