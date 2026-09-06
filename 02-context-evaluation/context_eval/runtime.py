from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

from .trace import ContextTrace


AUTH_ENVIRONMENT_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def has_api_authentication() -> bool:
    return any(os.environ.get(name) for name in AUTH_ENVIRONMENT_VARIABLES)


def base_options(
    *,
    cwd: Path,
    model: str,
    system_prompt: str,
    max_budget_usd: float,
    max_turns: int = 5,
    output_format: dict[str, Any] | None = None,
    tools: list[str] | None = None,
    allowed_tools: list[str] | None = None,
    mcp_servers: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
    agents: dict[str, Any] | None = None,
    setting_sources: list[str] | None = None,
    resume: str | None = None,
) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        cwd=cwd,
        model=model,
        tools=[] if tools is None else tools,
        allowed_tools=[] if allowed_tools is None else allowed_tools,
        permission_mode="dontAsk",
        mcp_servers={} if mcp_servers is None else mcp_servers,
        strict_mcp_config=True,
        setting_sources=[] if setting_sources is None else setting_sources,
        system_prompt=system_prompt,
        env={} if env is None else env,
        agents=agents,
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,
        output_format=output_format,
        resume=resume,
    )


async def run_client_query(
    *,
    prompt: str,
    options: ClaudeAgentOptions,
    trace: ContextTrace,
    snapshot_label: str | None = "final",
) -> ContextTrace:
    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for message in client.receive_response():
            trace.observe(message)
        if snapshot_label:
            try:
                trace.observe_context(snapshot_label, await client.get_context_usage())
            except Exception as error:
                trace.errors.append(
                    f"Context snapshot failed: {type(error).__name__}: {error}"
                )
    return trace
