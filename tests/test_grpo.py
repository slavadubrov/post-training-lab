import json
import math
import re
import unittest
from copy import deepcopy

from posttrain import grpo
from posttrain.data import read_rows
from posttrain.encode import IGNORE
from posttrain.rollout import cast, run_row
from posttrain.tasks import Task
from tasks.order_support import repeat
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
            for row in rows:
                for order in row["orders"]:
                    self.assertNotIn(order["order_id"], seen)
                    seen.add(order["order_id"])
                matches = [
                    o
                    for o in row["orders"]
                    if o["item"] in row["turns"][0].rstrip("?").split()
                ]
                kind = row["condition"]
                if kind == "ambiguous":
                    self.assertGreater(len(matches), 1)
                    self.assertIsNone(row["target"])
                else:
                    if kind == "single":
                        self.assertEqual(len(matches), 1)
                    if kind in {"before", "after"}:
                        cutoff = re.findall(r"2027-\d+-\d+", row["turns"][0])[0]
                        matches = [
                            o
                            for o in matches
                            if (o["ordered_on"] < cutoff) == (kind == "before")
                        ]
                    select = max if kind in {"latest", "before"} else min
                    self.assertEqual(
                        select(matches, key=lambda o: o["ordered_on"])["order_id"],
                        row["target"],
                    )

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
                    verdict = attempt(row, *outputs)["verdict"]
                    self.assertEqual(verdict["reward"], float(outputs in good))
            self.assertEqual(row, pristine)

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

        before = margin()
        grpo.update(
            model,
            "cpu",
            torch.optim.SGD(model.parameters(), lr=0.01),
            group,
            [1.0, -1.0],
        )
        self.assertGreater(margin(), before)
