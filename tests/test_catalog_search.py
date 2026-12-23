import math
import unittest
from unittest.mock import patch

from posttrain import grpo
from tasks import catalog_search as search
from tasks.catalog_search import report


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

    def test_short_retry_uses_the_requested_words_only_on_empty_results(self):
        rows = [
            {"id": "q", "turns": [q]} for q in ["red chair blue table", "red chair"]
        ]
        labels = {"q": {2: 3}}
        literal = [search.score(self.db, labels["q"], r["turns"][0]) for r in rows]
        last = report.short_retry(self.db, labels, rows, literal, slice(-2, None))
        self.assertEqual(last[0]["products"], [2])
        self.assertIs(last[1], literal[1])
        first = report.short_retry(self.db, labels, rows, literal, slice(1))
        self.assertEqual(first[0]["products"], [0, 1, 3])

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

    def test_skip_only_unanimous_groups(self):
        self.assertEqual(grpo.best_weights([1, 1], mixed_only=True), [0, 0])
        self.assertEqual(grpo.best_weights([1, 1, 0, 0], mixed_only=True), [2, 2, 0, 0])

    def test_supervised_control_shares_credit_only_between_best_positive_attempts(self):
        self.assertEqual(grpo.best_weights([0, 0.2, 0.1, 0]), [0, 4, 0, 0])
        self.assertEqual(grpo.best_weights([0.3, 0.3, 0.1, 0]), [2, 2, 0, 0])
        self.assertEqual(grpo.best_weights([1, 1]), [1, 1])
        self.assertEqual(grpo.best_weights([-1, 0]), [0, 0])
        for bad in ([1], [1, math.inf]):
            with self.assertRaises(ValueError):
                grpo.best_weights(bad)


class SearchComparison(unittest.TestCase):
    def test_report_rejects_a_changed_result(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from posttrain.data import save_json, sha256, write_rows

        request = {"id": "a", "turns": ["chair"]}
        turn = {"user": "chair", "calls": [], "error": None, "reply": "chair"}
        db = search.index([(1, "chair", "seating")])
        self.addCleanup(db.close)
        with (
            TemporaryDirectory() as tmp,
            patch.object(report, "DATA", Path(tmp)),
            patch.object(search, "catalog", return_value=(db, {"a": {1: 3}})),
        ):
            root = Path(tmp)
            data = root / "valid.jsonl"
            out = root / "valid-start"
            write_rows(data, [request])
            save_json(out / "summary.json", {"data_sha256": sha256(data)})
            verdict = search.grade(request, [turn])
            trace = {"id": "a", "turns": [turn], "verdict": verdict}
            write_rows(out / "traces.jsonl", [trace])
            self.assertEqual(
                report.evaluate(root, "valid", [request], "start"), [verdict]
            )
            verdict["reward"] = 0
            write_rows(out / "traces.jsonl", [trace])
            with self.assertRaisesRegex(ValueError, "cannot reproduce"):
                report.evaluate(root, "valid", [request], "start")

    def test_select_by_mean_and_break_ties_by_lower_rate(self):
        scores = {
            ("grpo", "5e-5"): 0.6,
            ("grpo", "1e-5"): 0.5,
            ("imitate", "1e-5"): 0.5,
            ("imitate", "5e-5"): 0.5,
        }
        self.assertEqual(report.select(scores), {"grpo": "5e-5", "imitate": "1e-5"})

    def test_retries_observe_inventory_only(self):
        miss = {"products": []}
        bad = {"products": [3], "reward": 0}
        good = {"products": [2], "reward": 1}
        self.assertEqual(report.retry_empty([bad, miss], [good, good]), [bad, good])
        with self.assertRaises(ValueError):
            report.retry_empty([bad], [])

    def test_trim_stops_at_nonempty_hits_or_five_dropped_words(self):
        db = search.index([(1, "oak chair", "chairs"), (2, "blue desk", "desks")])
        self.addCleanup(db.close)
        labels = {"a": {1: 0, 2: 3}}
        rows = [
            {"id": "a", "turns": [q]}
            for q in ["oak chair blue desk", "oak chair", "bad", "a b c d e f desk"]
        ]
        literal = [search.score(db, labels["a"], r["turns"][0]) for r in rows]
        front, calls = report.trim_words(db, labels, rows, literal, front=True)
        self.assertEqual([x["products"] for x in front], [[2], [1], [], []])
        self.assertEqual(calls, 7)
        back, _ = report.trim_words(db, labels, rows, literal, front=False)
        self.assertEqual(back[0]["products"], [1])

    def test_crossed_interval_keeps_seeds_and_requests_paired(self):
        a = [[0.5, 1.0], [1.0, 0.75]]
        b = [[0.0, 0.5], [0.5, 0.25]]
        self.assertEqual(report.crossed(a, b), (0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            report.crossed([[1], [1, 2]], [[1], [1, 2]])
        with self.assertRaises(ValueError):
            report.crossed(a, b[:1])
        with self.assertRaises(ValueError):
            report.crossed([], [])

    def test_paired_differences_resample_whole_queries(self):
        self.assertEqual(report.paired([1.0, 0.75], [0.5, 0.25]), (0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            report.paired([1.0], [])
