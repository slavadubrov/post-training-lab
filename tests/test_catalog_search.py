import math
import unittest
from unittest.mock import patch

from posttrain import grpo
from tasks import catalog_search as search


class CatalogSearch(unittest.TestCase):
    def setUp(self):
        self.db = search.index(
            [
                (0, "red chair", "seats"),
                (1, "red chair", "seats"),
                (2, "blue table", "desks"),
                (3, "red chair", "seats"),
            ]
        )
        self.addCleanup(self.db.close)
        self.labels = {1: 1, 2: 3, 3: 3}

    def test_judgments_are_unique_and_conflicts_are_removed(self):
        rows = [
            {"query_id": "a", "product_id": i, "label": label}
            for i, label in [
                (1, "Exact"),
                (1, "Exact"),
                (2, "Exact"),
                (2, "Partial"),
                (2, "Exact"),
            ]
        ]
        self.assertEqual(search.judgments(rows), {"a": {1: 3}})

    def test_unjudged_hits_keep_their_rank(self):
        result = search.score(self.db, self.labels, "red chairs")
        self.assertEqual(result["products"], [0, 1, 3])
        self.assertEqual(result["gains"], [None, 1, 3])
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(
            result["reward"], (1 / math.log2(3) + 1.5) / (3 + 3 / math.log2(3) + 0.5)
        )
        self.assertTrue(search.score(self.db, self.labels, "desks")["passed"])

    def test_all_words_and_literal_operators(self):
        for query in ("", "!:*", "red table", 'red" OR "table', "chair NOT table"):
            self.assertEqual(search.score(self.db, self.labels, query)["products"], [])
        result = search.score(self.db, self.labels, "red table", any_word=True)
        self.assertEqual(set(result["products"]), {0, 1, 2, 3})
        self.assertEqual(search.score(self.db, {1: 0}, "red")["reward"], 0)

    def test_top_ten_only(self):
        db = search.index((i, "mug", "cups") for i in range(12))
        self.addCleanup(db.close)
        result = search.score(db, {i: 3 for i in range(12)}, "mug")
        self.assertEqual(result["products"], list(range(10)))
        self.assertEqual(result["reward"], 1)

    def test_truncation_or_tool_call_cannot_earn_credit(self):
        row = {"id": "a"}
        with patch.object(
            search, "catalog", return_value=(self.db, {"a": self.labels})
        ):
            for error, calls in [("generation_token_limit", []), (None, [{}])]:
                result = search.grade(
                    row, [{"reply": "desks", "error": error, "calls": calls}]
                )
                self.assertEqual(result["reward"], 0)

    def test_supervised_control_shares_credit_only_between_best_positive_attempts(self):
        self.assertEqual(grpo.best_weights([0, 0.2, 0.1, 0]), [0, 4, 0, 0])
        self.assertEqual(grpo.best_weights([0.3, 0.3, 0.1, 0]), [2, 2, 0, 0])
        self.assertEqual(grpo.best_weights([1, 1]), [1, 1])
        self.assertEqual(grpo.best_weights([-1, 0]), [0, 0])
        for bad in ([1], [1, math.inf]):
            with self.assertRaises(ValueError):
                grpo.best_weights(bad)
