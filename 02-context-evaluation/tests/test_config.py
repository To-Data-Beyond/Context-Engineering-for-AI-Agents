import tempfile
import unittest
from pathlib import Path

from research_agent.config import ENGINEERED_PROMPT, engineered_options, naive_options
from research_agent.tools import build_research_server
from research_agent.workspace import initialize_workspace


CORPUS = Path(__file__).resolve().parent.parent / "knowledge" / "memory_approaches.json"


class ConfigTests(unittest.TestCase):
    def test_naive_disables_selection_and_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = root / "environment"
            (environment / "artifacts").mkdir(parents=True)
            server = build_research_server(CORPUS, environment)
            options = naive_options(
                run_root=root,
                server=server,
                model="sonnet",
                max_budget_usd=1.0,
            )

            self.assertEqual("false", options.env["ENABLE_TOOL_SEARCH"])
            self.assertIsNone(options.agents)
            self.assertIsNone(options.hooks)
            self.assertEqual([], options.setting_sources)

    def test_engineered_enables_all_four_context_operations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = initialize_workspace(root, "question")
            server = build_research_server(CORPUS, workspace)
            options = engineered_options(
                run_root=root,
                workspace=workspace,
                server=server,
                model="sonnet",
                max_budget_usd=1.0,
            )

            self.assertEqual("true", options.env["ENABLE_TOOL_SEARCH"])
            self.assertEqual(
                {"paper-researcher", "github-researcher", "fact-checker"},
                set(options.agents or {}),
            )
            self.assertIn("PreCompact", options.hooks or {})
            self.assertEqual(["project"], options.setting_sources)
            self.assertIn("Write", options.tools or [])
            self.assertIn("Agent", options.tools or [])
            self.assertIn("never set run_in_background", ENGINEERED_PROMPT)
            self.assertIn("Completion requires all three", ENGINEERED_PROMPT)
            self.assertIn("subagent handoffs", ENGINEERED_PROMPT)


if __name__ == "__main__":
    unittest.main()
