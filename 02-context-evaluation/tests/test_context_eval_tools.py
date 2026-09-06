import json
import unittest
from pathlib import Path

from context_eval.experiments import USEFUL_ABLATION_IDS, build_ablation_context
from context_eval.runner import ABLATION_VARIANTS, BudgetLedger
from context_eval.tools import (
    DISTRACTOR_CATALOG_TOOLS,
    REQUIRED_CATALOG_TOOLS,
    lexical_search,
)


DATA = Path(__file__).resolve().parent.parent / "eval_data"


class ContextEvalToolTests(unittest.TestCase):
    def test_catalog_contains_three_required_and_47_distractors(self):
        self.assertEqual(3, len(REQUIRED_CATALOG_TOOLS))
        self.assertEqual(47, len(DISTRACTOR_CATALOG_TOOLS))
        self.assertEqual(
            50,
            len(set(REQUIRED_CATALOG_TOOLS) | set(DISTRACTOR_CATALOG_TOOLS)),
        )

    def test_lexical_search_is_bounded(self):
        records = [
            {"id": "A", "text": "OAuth callback exact match"},
            {"id": "B", "text": "Redis persistence"},
            {"id": "C", "text": "Python callback runtime"},
        ]
        result = lexical_search(records, "OAuth callback failure", 2)
        self.assertEqual(2, len(result))
        self.assertEqual("A", result[0]["id"])

    def test_evaluated_ablation_exposes_only_useful_items(self):
        fixture = json.loads((DATA / "ablation_task.json").read_text())
        items, groups = build_ablation_context(fixture, "evaluated")
        self.assertEqual(USEFUL_ABLATION_IDS, {item["id"] for item in items})
        self.assertIn("subagent_handoff", groups)

    def test_every_ablation_variant_builds_context(self):
        fixture = json.loads((DATA / "ablation_task.json").read_text())
        for variant in ABLATION_VARIANTS:
            with self.subTest(variant=variant):
                items, groups = build_ablation_context(fixture, variant)
                self.assertTrue(items)
                self.assertTrue(groups)

    def test_budget_ledger_reserves_headroom(self):
        ledger = BudgetLedger(cap_usd=2.0, reserve_usd=0.75)
        ledger.record({"trace": {"estimated_cost_usd": 1.3}})
        self.assertFalse(ledger.can_start())

    def test_fixtures_have_unique_ids(self):
        for name in (
            "write_case.json",
            "selection_case.json",
            "compression_case.json",
            "stress_cases.json",
        ):
            with self.subTest(name=name):
                payload = json.loads((DATA / name).read_text())
                groups = [
                    payload.get("observations", []),
                    payload.get("memory", []),
                    payload.get("knowledge", []),
                    payload.get("facts", []),
                    payload.get("cases", []),
                ]
                ids = [item["id"] for group in groups for item in group]
                self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
