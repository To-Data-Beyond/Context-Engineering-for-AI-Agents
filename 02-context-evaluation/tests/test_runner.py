import tempfile
import unittest
from pathlib import Path

from research_agent.runner import _report_meets_contract


class RunnerTests(unittest.TestCase):
    def test_report_contract_requires_substance_and_two_citations(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "final_report.md"
            self.assertFalse(_report_meets_contract(report))

            report.write_text("short https://example.com/one", encoding="utf-8")
            self.assertFalse(_report_meets_contract(report))

            report.write_text(
                "Evidence " * 80
                + "https://example.com/one https://example.com/two",
                encoding="utf-8",
            )
            self.assertTrue(_report_meets_contract(report))


if __name__ == "__main__":
    unittest.main()
