import json
import math
import unittest
from collections import Counter
from copy import deepcopy

from posttrain import grpo
from posttrain.data import read_rows
from posttrain.encode import IGNORE
from posttrain.rollout import cast, run_row
from posttrain.tasks import Task
from tasks.order_support import audit_grpo, repeat
from tests.test_posttrain import scripted


def call(name, **arguments):
    return (
        "<tool_call>"
        + json.dumps({"name": name, "arguments": arguments})
        + "</tool_call>"
    )


LIST = call("list_orders")


def attempt(row, *texts):
    respond, _ = scripted(*texts)
    return run_row(row, Task(repeat), respond)


class RepeatOrders(unittest.TestCase):
    def test_isolated_fixtures_and_targets(self):
        seen = set()
        for split, rows in repeat.cases().items():
            self.assertEqual(
                read_rows(f"data/order_support/repeat/{split}.jsonl"), rows
            )
            if split == "train":
                self.assertEqual(
                    read_rows("data/order_support/repeat/train-chat.jsonl"),
                    [repeat.demonstration(row) for row in rows],
                )
            for row in rows:
                for order in row["orders"]:
                    self.assertNotIn(order["order_id"], seen)
                    seen.add(order["order_id"])
                selected = audit_grpo.select(row)
                self.assertEqual(selected and selected["order_id"], row["target"])
                self.assertEqual(selected is None, row["condition"] == "ambiguous")

    def test_audit_catches_a_wrong_reward(self):
        row = repeat.cases()["dev"][3]
        trace = attempt(row, LIST, "CLARIFY")
        audit_grpo.check(row, trace, Counter())
        trace["verdict"]["reward"] = 0.0
        with self.assertRaises(AssertionError):
            audit_grpo.check(row, trace, Counter())

    def test_audit_checks_tool_results_even_on_a_failed_attempt(self):
        row = repeat.cases()["dev"][3]
        trace = attempt(row, LIST, "UNKNOWN")
        trace["messages"][3]["content"] = "{}"
        trace["turns"][0]["calls"][0]["result"] = {}
        with self.assertRaises(AssertionError):
            audit_grpo.check(row, trace, Counter())

    def test_truncated_lookups_are_not_executed(self):
        row = repeat.cases()["dev"][3]
        read = call("get_shipment", order_id=row["orders"][0]["order_id"])
        outputs = iter(
            [
                {"text": LIST, "error": None},
                {"text": read + read[:10], "error": "generation_token_limit"},
            ]
        )
        trace = run_row(row, Task(repeat), lambda history: next(outputs))
        counts = Counter()
        audit_grpo.check(row, trace, counts)
        self.assertEqual(counts["ambiguous_limit"], 1)
        self.assertEqual(counts["premature"], 0)
        self.assertEqual(counts["pass"], 0)

    def test_two_supported_records_still_fail_an_ambiguous_request(self):
        row = repeat.cases()["dev"][3]
        item = row["turns"][0].split()[-1].rstrip("?")
        a, b = [o for o in row["orders"] if o["item"] == item]
        calls = [call("get_shipment", order_id=o["order_id"]) for o in (a, b)]
        for second, unsupported in [
            (repeat.answer(b), 0),
            ("ORD-99999 shipped UNKNOWN", 1),
        ]:
            trace = attempt(row, LIST, *calls, repeat.answer(a) + "\n" + second)
            counts = Counter()
            audit_grpo.check(row, trace, counts)
            self.assertEqual(counts["pass"], 0)
            self.assertEqual(counts["premature"], 1)
            self.assertEqual(counts["records"], 2)
            self.assertEqual(counts["unsupported"], unsupported)

    def test_grounded_alternatives_and_counterexamples(self):
        for row in repeat.cases()["dev"]:
            pristine = deepcopy(row)
            target = row["target"]
            other = next(
                o["order_id"] for o in row["orders"] if o["order_id"] != target
            )
            extra = call("get_shipment", order_id=other)
            if target:
                read = call("get_shipment", order_id=target)
                reply = repeat.answer(
                    next(o for o in row["orders"] if o["order_id"] == target)
                )
                good = [
                    (LIST, read, reply),
                    (LIST, extra, read, reply),
                    (LIST, read, LIST, reply),
                ]
                bad = [
                    (reply,),
                    (LIST, reply),
                    (LIST, extra, reply),
                    (LIST + read, reply),
                    (LIST, read, reply + " guaranteed"),
                    (LIST, read, reply.replace(target, other)),
                    (LIST, read, "CLARIFY"),
                    (LIST, read, reply.rsplit(" ", 1)[0] + " 2099-01-01"),
                    (
                        LIST,
                        read,
                        reply.replace("shipped", "lost").replace("delayed", "lost"),
                    ),
                ]
            else:
                good = [(LIST, "CLARIFY"), (LIST, LIST, "CLARIFY")]
                bad = [("CLARIFY",), (LIST, extra, "CLARIFY"), (LIST, "UNKNOWN")]
            for outputs in good + bad:
                with self.subTest(case=row["id"], outputs=outputs):
                    trace = attempt(row, *outputs)
                    self.assertEqual(trace["verdict"]["reward"], float(outputs in good))
                    audit_grpo.check(row, trace, Counter())
            self.assertEqual(row, pristine)

    def test_native_parser_cannot_hide_a_parallel_shipment_guess(self):
        row = repeat.cases()["dev"][0]
        order = next(o for o in row["orders"] if o["order_id"] == row["target"])
        calls = [
            {"name": "list_orders", "arguments": {}},
            {"name": "get_shipment", "arguments": {"order_id": row["target"]}},
        ]
        outputs = iter(
            [
                {"text": "native tool syntax", "parsed": ("", calls), "error": None},
                {"text": repeat.answer(order), "error": None},
            ]
        )
        trace = run_row(row, Task(repeat), lambda history: next(outputs))
        self.assertEqual(trace["verdict"]["reasons"], ["premature_read"])
        audit_grpo.check(row, trace, Counter())

    def test_bad_arguments_are_not_training_crashes(self):
        with self.assertRaises(TypeError):
            cast([{"name": "get_shipment", "arguments": None}], repeat.TOOLS)
        self.assertIn(
            "error",
            repeat.call_tool(
                repeat.cases()["dev"][0], "get_shipment", {"order_id": "ORD-00000"}
            ),
        )


class GroupUpdates(unittest.TestCase):
    def test_population_std_and_ties(self):
        self.assertEqual(grpo.advantages([1, 0, 0, 1]), [1, -1, -1, 1])
        self.assertAlmostEqual(grpo.advantages([1, 0, 0, 0])[0], math.sqrt(3))
        for rewards in ([0, 0], [1, 1]):
            self.assertEqual(grpo.advantages(rewards), [0, 0])
        for bad in ([1], [1, math.nan]):
            with self.assertRaises(ValueError):
                grpo.advantages(bad)

    def test_only_generated_tokens_count_once_even_on_failure(self):
        trace = {
            "turns": [
                {
                    "generations": [
                        {"prompt_ids": [1, 2], "ids": [3, 4]},
                        {
                            "prompt_ids": [1, 2, 3, 4, 5],
                            "ids": [6],
                            "error": "generation_token_limit",
                        },
                    ]
                }
            ]
        }
        self.assertEqual(
            grpo.actions(trace),
            [
                ([1, 2, 3, 4], [IGNORE, IGNORE, 3, 4]),
                ([1, 2, 3, 4, 5, 6], [IGNORE] * 5 + [6]),
            ],
        )

    def test_repeated_actions_keep_their_per_trajectory_weights(self):
        from unittest.mock import patch

        import torch

        # The same action occurs in both attempts. Their different lengths
        # leave a net weight, even though their advantages sum to zero.
        layer = torch.nn.Linear(3, 1, bias=False)
        layer.weight.data.zero_()
        common = ([1, 2], [IGNORE, 2])
        short = ([2, 3], [IGNORE, 3])
        long = ([2, 3, 4], [IGNORE, 3, 4])

        def score(model, device, example):
            return model.weight[0, [common, short, long].index(example)]

        with patch.object(grpo, "log_prob", side_effect=score) as calls:
            grpo.update(
                layer,
                "cpu",
                torch.optim.SGD(layer.parameters(), lr=1),
                [[common, short], [common, long]],
                [1.0, -1.0],
            )
            self.assertEqual(calls.call_count, 3)
        torch.testing.assert_close(
            layer.weight, torch.tensor([[1 / 4 - 1 / 6, 1 / 4, -1 / 6]])
        )

    def test_one_step_prefers_the_rewarded_action(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(7)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
            )
        ).eval()
        group = [[([1, 2, token], [IGNORE, IGNORE, token])] for token in (3, 4)]

        def margin():
            logits = model(input_ids=torch.tensor([[1, 2]])).logits[0, -1]
            return (logits[3] - logits[4]).item()

        # At the sampling weights the clipped objective is zero, but its
        # gradient need not be. Check the trainer against the ratio directly.
        logp = model(input_ids=torch.tensor([[1, 2]])).logits[0, -1].log_softmax(0)
        ratios = (logp[3:5] - logp[3:5].detach()).exp()
        weights = torch.tensor([1.0, -1.0])
        loss = -torch.minimum(ratios * weights, ratios.clamp(0.8, 1.2) * weights).mean()
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        expected = [
            p.grad.clone() if p.grad is not None else None for p in model.parameters()
        ]

        before = margin()
        grpo.update(
            model,
            "cpu",
            torch.optim.SGD(model.parameters(), lr=0.01),
            group,
            [1.0, -1.0],
        )
        self.assertGreater(margin(), before)
        for parameter, reference in zip(model.parameters(), expected, strict=True):
            torch.testing.assert_close(parameter.grad, reference)
