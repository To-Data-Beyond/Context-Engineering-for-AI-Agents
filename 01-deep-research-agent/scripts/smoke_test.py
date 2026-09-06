from __future__ import annotations

import asyncio

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query


async def main() -> None:
    options = ClaudeAgentOptions(
        model="sonnet",
        tools=[],
        allowed_tools=[],
        permission_mode="dontAsk",
        max_turns=1,
        max_budget_usd=0.10,
    )
    async for message in query(
        prompt="Reply with exactly OPENROUTER_OK and do not call tools.",
        options=options,
    ):
        if isinstance(message, ResultMessage):
            models = sorted((message.model_usage or {}).keys())
            print(f"subtype={message.subtype}")
            print(f"result={message.result or ''}")
            print(f"models={','.join(models)}")


if __name__ == "__main__":
    asyncio.run(main())
