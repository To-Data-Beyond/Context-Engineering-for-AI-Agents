import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from research_agent.hooks import build_precompact_hook
from research_agent.workspace import initialize_workspace


class HookTests(unittest.TestCase):
    def test_precompact_archives_transcript_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = initialize_workspace(root, "question")
            transcript = root / "session.jsonl"
            transcript.write_text('{"type":"user","message":"question"}\n')
            hook = build_precompact_hook(workspace)

            asyncio.run(
                hook(
                    {
                        "session_id": "session-123",
                        "transcript_path": str(transcript),
                        "cwd": str(root),
                        "hook_event_name": "PreCompact",
                        "trigger": "manual",
                        "custom_instructions": None,
                    },
                    None,
                    None,
                )
            )

            checkpoint_dir = workspace / "checkpoints"
            transcript_copies = list(checkpoint_dir.glob("*.jsonl"))
            metadata_files = list(checkpoint_dir.glob("*.json"))
            self.assertEqual(1, len(transcript_copies))
            self.assertEqual(transcript.read_text(), transcript_copies[0].read_text())
            self.assertTrue(json.loads(metadata_files[0].read_text())["archived"])


if __name__ == "__main__":
    unittest.main()
