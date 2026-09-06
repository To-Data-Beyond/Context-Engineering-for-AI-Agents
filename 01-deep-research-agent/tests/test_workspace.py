import json
import tempfile
import unittest
from pathlib import Path

from research_agent.workspace import (
    initialize_workspace,
    materialize_source,
    safe_artifact_path,
    search_corpus,
)


CORPUS = Path(__file__).resolve().parent.parent / "knowledge" / "memory_approaches.json"


class WorkspaceTests(unittest.TestCase):
    def test_initializes_structured_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = initialize_workspace(Path(directory), "How should memory work?")

            self.assertIn("How should memory work?", (workspace / "plan.md").read_text())
            self.assertEqual([], json.loads((workspace / "sources.json").read_text()))
            self.assertTrue((workspace / "artifacts").is_dir())
            self.assertTrue((workspace / "checkpoints").is_dir())

    def test_search_returns_bounded_cited_results(self):
        results = search_corpus(CORPUS, "retrieval memory trade-offs", top_k=3)

        self.assertLessEqual(len(results), 3)
        self.assertGreater(len(results), 0)
        self.assertTrue(all(result["url"].startswith("https://") for result in results))

    def test_search_rejects_invalid_top_k(self):
        with self.assertRaisesRegex(ValueError, "top_k must be between 1 and 10"):
            search_corpus(CORPUS, "memory", top_k=0)

    def test_artifact_path_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = initialize_workspace(Path(directory), "question")
            with self.assertRaisesRegex(ValueError, "artifact name"):
                safe_artifact_path(workspace, "../outside.txt")

    def test_materialize_returns_metadata_instead_of_full_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = initialize_workspace(Path(directory), "question")
            result = materialize_source(CORPUS, workspace, "memgpt")

            self.assertTrue(Path(result["path"]).is_file())
            self.assertGreater(result["characters"], len(result["preview"]))
            self.assertNotIn("Generative Agents", result["preview"])


if __name__ == "__main__":
    unittest.main()
