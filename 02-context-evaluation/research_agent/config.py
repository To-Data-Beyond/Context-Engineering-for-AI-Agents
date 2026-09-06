from __future__ import annotations

from pathlib import Path

from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, HookMatcher

from .hooks import build_precompact_hook


NAIVE_PROMPT = """You are a technical research agent. Answer the user's question with a cited report.

Use the available web and local-knowledge tools. Call load_knowledge_corpus so the
whole local collection is available during synthesis. Keep all findings in the
conversation. Do not create workspace notes or delegate to subagents.
"""


ENGINEERED_PROMPT = """You are the lead technical research agent.

At every step, decide what Claude needs to see and what should stay in the
workspace or a subagent. Follow this sequence:

1. Write a research plan to workspace/plan.md.
2. Keep cited claims and contradictions in workspace/research_notes.md, source
   records in workspace/sources.json, and unresolved work in
   workspace/open_questions.md.
3. Use search_knowledge with top_k=5 instead of loading the full local corpus.
4. Invoke paper-researcher and github-researcher exactly once each. Run both
   synchronously: never set run_in_background, and wait for both final messages.
   After consolidating their evidence, invoke fact-checker exactly once,
   synchronously, with only the claims and citations it must verify.
5. Read only the workspace file needed for the current step.
6. Write the cited final report to workspace/final_report.md and return it.

You can search for tools covering local knowledge, source listing, and artifact
materialization. Do not load every tool or every workspace file preemptively.
Do not return while a subagent is still running. Completion requires all three
subagent handoffs and a non-empty workspace/final_report.md.
Do not invoke any other agent type or invoke a named subagent more than once.
"""


def research_subagents(model: str) -> dict[str, AgentDefinition]:
    return {
        "paper-researcher": AgentDefinition(
            description="Analyzes primary research papers for memory mechanisms and trade-offs.",
            prompt=(
                "Investigate only the assigned paper question. Search local knowledge "
                "first, use at most two WebSearch and two WebFetch calls, and return at "
                "most three findings with URLs and explicit limitations."
            ),
            tools=["WebSearch", "WebFetch", "mcp__research__search_knowledge"],
            model=model,
        ),
        "github-researcher": AgentDefinition(
            description="Checks official repositories and implementation documentation.",
            prompt=(
                "Investigate only the assigned implementation question. Prefer official "
                "repositories and docs. Use at most two WebSearch and two WebFetch calls. "
                "Return at most three findings with URLs and version constraints."
            ),
            tools=["WebSearch", "WebFetch", "mcp__research__list_knowledge_sources"],
            model=model,
        ),
        "fact-checker": AgentDefinition(
            description="Checks disputed claims, citations, dates, and unsupported certainty.",
            prompt=(
                "Check only the claims supplied by the parent. Mark each confirmed, "
                "contradicted, or unverifiable. Use supplied URLs first, make at most three "
                "WebFetch calls, and do not perform broad discovery. Return corrections "
                "and primary-source URLs."
            ),
            tools=["WebSearch", "WebFetch", "mcp__research__search_knowledge"],
            model=model,
        ),
    }


def naive_options(
    *,
    run_root: Path,
    server,
    model: str,
    max_budget_usd: float,
) -> ClaudeAgentOptions:
    tools = ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]
    return ClaudeAgentOptions(
        cwd=run_root,
        model=model,
        tools=tools,
        allowed_tools=[*tools, "mcp__research__*"],
        permission_mode="dontAsk",
        mcp_servers={"research": server},
        strict_mcp_config=True,
        setting_sources=[],
        system_prompt={
            "type": "preset",
            "preset": "claude_code",
            "append": NAIVE_PROMPT,
        },
        env={"ENABLE_TOOL_SEARCH": "false"},
        max_turns=20,
        max_budget_usd=max_budget_usd,
    )


def engineered_options(
    *,
    run_root: Path,
    workspace: Path,
    server,
    model: str,
    max_budget_usd: float,
) -> ClaudeAgentOptions:
    tools = [
        "Read",
        "Write",
        "Edit",
        "Glob",
        "Grep",
        "WebSearch",
        "WebFetch",
        "Agent",
    ]
    return ClaudeAgentOptions(
        cwd=run_root,
        model=model,
        tools=tools,
        allowed_tools=[*tools, "mcp__research__*"],
        permission_mode="dontAsk",
        mcp_servers={"research": server},
        strict_mcp_config=True,
        setting_sources=["project"],
        system_prompt={
            "type": "preset",
            "preset": "claude_code",
            "append": ENGINEERED_PROMPT,
        },
        env={"ENABLE_TOOL_SEARCH": "true"},
        hooks={
            "PreCompact": [
                HookMatcher(hooks=[build_precompact_hook(workspace)])
            ]
        },
        agents=research_subagents(model),
        max_turns=30,
        max_budget_usd=max_budget_usd,
    )
