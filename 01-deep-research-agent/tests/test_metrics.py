import unittest

from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from research_agent.metrics import RunMetrics


class MetricsTests(unittest.TestCase):
    def test_collects_deduplicated_steps_tools_and_compaction(self):
        metrics = RunMetrics(mode="engineered", sdk_version="0.2.139", model="sonnet")
        usage = {
            "input_tokens": 100,
            "cache_creation_input_tokens": 20,
            "cache_read_input_tokens": 30,
        }
        message = AssistantMessage(
            content=[ToolUseBlock(id="tool-1", name="Agent", input={})],
            model="sonnet",
            usage=usage,
            message_id="message-1",
        )
        metrics.observe(message)
        metrics.observe(message)
        metrics.observe(
            UserMessage(
                content=[ToolResultBlock(tool_use_id="tool-1", content="summary")]
            )
        )
        metrics.observe(SystemMessage(subtype="compact_boundary", data={}))
        metrics.observe(
            ResultMessage(
                subtype="success",
                duration_ms=10,
                duration_api_ms=8,
                is_error=False,
                num_turns=1,
                session_id="session-1",
                total_cost_usd=0.01,
                usage={"input_tokens": 100},
                result="See https://example.com/one and https://example.com/two",
                model_usage={
                    "sonnet": {
                        "inputTokens": 100,
                        "outputTokens": 10,
                        "cacheReadInputTokens": 20,
                        "cacheCreationInputTokens": 30,
                        "webSearchRequests": 0,
                        "costUSD": 0.01,
                        "contextWindow": 200000,
                        "maxOutputTokens": 64000,
                    }
                },
            )
        )
        metrics.evaluate_task()
        metrics.observe_context(
            {
                "totalTokens": 1234,
                "mcpTools": [],
                "messageBreakdown": {
                    "toolCallTokens": 50,
                    "toolResultTokens": 75,
                },
            }
        )

        self.assertEqual(1, metrics.steps)
        self.assertEqual(150, metrics.total_step_input_tokens)
        self.assertEqual(150, metrics.total_tree_input_tokens)
        self.assertEqual(2, metrics.tool_calls)
        self.assertEqual(2, metrics.lead_tool_calls)
        self.assertEqual(2, metrics.subagents_spawned)
        self.assertEqual(len("summary"), metrics.tool_result_characters)
        self.assertEqual(len("summary"), metrics.lead_tool_result_characters)
        self.assertEqual(50, metrics.final_tool_call_tokens)
        self.assertEqual(75, metrics.final_tool_result_tokens)
        self.assertEqual(1, metrics.compactions)
        self.assertTrue(metrics.sdk_success)
        self.assertTrue(metrics.artifact_success)
        self.assertTrue(metrics.task_success)

    def test_not_logged_in_is_not_counted_as_success(self):
        metrics = RunMetrics(mode="naive", sdk_version="0.2.139", model="sonnet")
        metrics.observe(
            ResultMessage(
                subtype="success",
                duration_ms=0,
                duration_api_ms=0,
                is_error=False,
                num_turns=0,
                session_id="session-1",
                total_cost_usd=0,
                usage={},
                result="Not logged in - Please run /login",
            )
        )
        metrics.evaluate_task()
        self.assertFalse(metrics.sdk_success)
        self.assertFalse(metrics.artifact_success)
        self.assertFalse(metrics.task_success)

    def test_aggregates_multiple_query_results(self):
        metrics = RunMetrics(mode="engineered", sdk_version="0.2.139", model="sonnet")
        for cost in (0.01, 0.02):
            metrics.observe(
                ResultMessage(
                    subtype="success",
                    duration_ms=0,
                    duration_api_ms=0,
                    is_error=False,
                    num_turns=1,
                    session_id="session-1",
                    total_cost_usd=cost,
                    usage={"input_tokens": 100},
                    result="See https://example.com/one and https://example.com/two",
                    model_usage={
                        "sonnet": {
                            "inputTokens": 100,
                            "outputTokens": 10,
                            "cacheReadInputTokens": 20,
                            "cacheCreationInputTokens": 30,
                            "webSearchRequests": 0,
                            "costUSD": cost,
                            "contextWindow": 200000,
                            "maxOutputTokens": 32000,
                        }
                    },
                )
            )

        self.assertEqual(2, metrics.query_results)
        self.assertAlmostEqual(0.03, metrics.estimated_cost_usd or 0)
        self.assertEqual(300, metrics.total_tree_input_tokens)
        self.assertEqual(200, metrics.model_usage["sonnet"]["inputTokens"])


if __name__ == "__main__":
    unittest.main()
