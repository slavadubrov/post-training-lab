import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tasks.order_support.cases import ROOTS, cases, demonstration
from tasks.order_support.grading import grade
from tasks.order_support.study_data import study_cohorts
from tests.test_grading import reference_trace


class StudyDataTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "study.json"
        pilot = json.loads(ROOTS.read_text())
        self.pack: dict = {k: pilot[k] for k in ("train", "dev")}

    def load(self, limit=None):
        self.path.write_text(json.dumps(self.pack))
        return study_cohorts(limit, self.path)

    def test_subsets_are_nested_and_keep_every_wording_and_eta_twin(self):
        full, dev = study_cohorts(None, None)
        self.assertEqual(full, cases("train"))
        self.assertEqual(dev, cases("dev"))
        previous = set()
        for limit in range(1, 6):
            selected, current_dev = self.load(limit)
            groups = {c.group for c in selected}
            self.assertEqual(len(groups), limit)
            self.assertEqual(selected, [c for c in full if c.group in groups])
            self.assertTrue(previous < groups)
            self.assertEqual(current_dev, dev)
            previous = groups
        for limit in (0, 6):
            with self.assertRaises(ValueError):
                self.load(limit)

    def test_reviewer_can_supply_exact_training_replies_only(self):
        example = cases("train")[0]
        self.pack["reference_replies"] = {
            example.id: ["Your lamp has shipped. The carrier has no estimate."]
        }
        train, _ = self.load()
        changed = demonstration(train[0])
        original = demonstration(example)
        self.assertEqual(changed[:-1], original[:-1])
        self.assertEqual(
            changed[-1]["content"], self.pack["reference_replies"][example.id][0]
        )
        self.pack["reference_replies"] = {cases("dev")[0].id: ["held-out answer"]}
        with self.assertRaisesRegex(ValueError, "only training"):
            self.load()

    def test_rejects_split_leakage_and_inconsistent_scenarios(self):
        train = self.pack["train"][0]
        dev = self.pack["dev"][0]
        for field in ("group", "customer", "orders"):
            with self.subTest(field=field):
                old = dev[field]
                dev[field] = train[field]
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    self.load()
                dev[field] = old
        train["orders"][0]["eta"] = None
        with self.assertRaisesRegex(ValueError, "eta_pair"):
            self.load()
        self.pack["confirm"] = self.pack["dev"]
        with self.assertRaisesRegex(ValueError, "train and dev only"):
            self.load()

    def test_expanded_pack_has_fresh_customers_and_valid_training_answers(self):
        path = ROOTS.with_name("size-study.json")
        train, dev = study_cohorts(50, path)
        small, same_dev = study_cohorts(10, path)
        self.assertEqual((len(small), len(train), len(dev)), (12, 60, 12))
        self.assertEqual(len({case.customer for case in dev}), 10)
        self.assertEqual(same_dev, dev)
        self.assertLess({case.id for case in small}, {case.id for case in train})
        earlier = json.loads(ROOTS.read_text())
        previous_orders = {
            o["id"] for split in earlier.values() for g in split for o in g["orders"]
        }
        previous_customers = {
            g["customer"] for split in earlier.values() for g in split
        }
        self.assertTrue(previous_customers.isdisjoint(c.customer for c in train + dev))
        self.assertTrue(
            previous_orders.isdisjoint(o.id for c in train + dev for o in c.orders)
        )
        for case in train:
            with self.subTest(case=case.id):
                self.assertEqual(
                    grade(case, reference_trace(case)), {"passed": True, "reasons": []}
                )
