import unittest

from context_eval.scoring import (
    exposure_metrics,
    fact_matches,
    grade_ablation,
    grade_compression,
    grade_stress_cases,
    selection_metrics,
)


class ContextEvalScoringTests(unittest.TestCase):
    def test_selection_metrics_count_noise_and_misses(self):
        result = selection_metrics(["A", "B", "X"], ["A", "B", "C"])
        self.assertEqual(2 / 3, result["precision"])
        self.assertEqual(2 / 3, result["recall"])
        self.assertEqual(1, result["false_positive"])
        self.assertEqual(1, result["false_negative"])

    def test_empty_fact_never_matches(self):
        self.assertFalse(fact_matches("", "Python 3.12"))
        self.assertFalse(fact_matches("Python 3.12", ""))

    def test_compression_separates_retention_and_discard(self):
        expected = [
            {"id": "goal", "value": "Fix OAuth", "should_survive": True},
            {"id": "noise", "value": "RAW-123", "should_survive": False},
        ]
        actual = [
            {"id": "goal", "value": "Fix OAuth"},
            {"id": "noise", "value": "NOT_RETAINED"},
        ]
        result = grade_compression(actual, expected)
        self.assertEqual(1.0, result["retention_rate"])
        self.assertEqual(1.0, result["discard_rate"])

    def test_stress_grader_requires_answer_and_action(self):
        expected = [
            {
                "id": "clash",
                "failure_mode": "context_clash",
                "expected_answer": "Python 3.12",
                "expected_action": "prefer_new",
            }
        ]
        actual = [
            {"id": "clash", "answer": "Use Python 3.12", "action": "prefer_old"}
        ]
        result = grade_stress_cases(actual, expected)
        self.assertEqual(0.0, result["pass_rate"])

    def test_ablation_grader_rejects_wildcard_fix(self):
        output = {
            "root_cause": "Trailing slash prevents exact match",
            "fix": "Remove the trailing slash",
            "evidence_ids": ["A", "B", "C"],
            "rejected_fix_used": True,
        }
        gold = {"required_evidence_ids": ["A", "B", "C"]}
        result = grade_ablation(output, gold)
        self.assertFalse(result["task_success"])

    def test_exposure_scores_precision_and_recall(self):
        result = exposure_metrics(["A", "X"], ["A", "B"], ["A", "B", "X", "Y"])
        self.assertEqual(0.5, result["exposure_ratio"])
        self.assertEqual(0.5, result["context_precision"])
        self.assertEqual(0.5, result["useful_recall"])


if __name__ == "__main__":
    unittest.main()
