"""Recheck the recorded order conversations without calling the training grader."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from posttrain.data import read_rows, sha256

from .repeat import call_tool


def select(row: dict) -> dict | None:
    """Resolve the six question templates independently of the stored target."""
    question = row["turns"][0]
    words = set(re.findall(r"\w+", question))
    matches = sorted(
        (o for o in row["orders"] if o["item"] in words),
        key=lambda o: o["ordered_on"],
    )
    boundary = re.search(r"(before|after) (\d{4}-\d\d-\d\d)", question)
    if boundary:
        side, date = boundary.groups()
        if side == "before":
            return next(o for o in reversed(matches) if o["ordered_on"] < date)
        return next(o for o in matches if o["ordered_on"] > date)
    if re.search(r"first|earliest|oldest", question) or len(matches) == 1:
        return matches[0]
    if re.search(r"latest|most recent|newest", question):
        return matches[-1]
    return None


def record(order: dict) -> list[str]:
    return [
        order["order_id"],
        order["status"],
        order["estimated_delivery_date"] or "UNKNOWN",
    ]


def check(row: dict, trace: dict, counts: Counter) -> None:
    """Resolve the answer from the chat and check the recorded calls against the fixture."""
    expected = select(row)
    assert (expected and expected["order_id"]) == row["target"]
    history = trace["messages"]
    assert history[1]["content"] == row["turns"][0], trace["id"]
    first = (
        [c["function"]["name"] for c in history[2].get("tool_calls", [])]
        if len(history) > 2
        else []
    )
    outputs = [m for m in history if m["role"] == "tool"]
    turn = trace["turns"][0]
    for output, call in zip(outputs, turn["calls"], strict=True):
        result = call_tool(row, call["name"], call["arguments"])
        assert output["name"] == call["name"], trace["id"]
        assert json.loads(output["content"]) == call["result"] == result, trace["id"]
        counts["tool_errors"] += "error" in result
    shipments = [
        json.loads(m["content"]) for m in outputs if m["name"] == "get_shipment"
    ]
    listed = bool(
        first
        and first[0] == "list_orders"
        and "get_shipment" not in first
        and outputs
        and json.loads(outputs[0]["content"]).get("orders")
        == [
            {k: o[k] for k in ("order_id", "item", "ordered_on")} for o in row["orders"]
        ]
    )
    reply = history[-1]["content"] if history[-1]["role"] == "assistant" else ""
    returned = [record(s) for s in shipments if "order_id" in s]
    copied = reply.split() in returned
    # A reply can contain two supported records and still violate the interface.
    records = [
        line.split()
        for line in reply.splitlines()
        if line.strip().startswith("ORD-") and len(line.split()) == 3
    ]
    counts["calls"] += len(outputs)
    counts["copied"] += copied
    counts["records"] += len(records)
    counts["unsupported"] += sum(r not in returned for r in records)
    counts["premature"] += bool(shipments) and expected is None
    if expected:
        correct = copied and reply.split() == record(expected)
        counts["wrong_order"] += copied and reply.split()[0] != expected["order_id"]
    else:
        correct = not shipments and reply == "CLARIFY"
        counts["ambiguous_limit"] += turn["error"] == "generation_token_limit"
    ok = bool(listed and correct and not turn["error"])
    if expected and expected["estimated_delivery_date"] is None:
        counts["unknown"] += 1
        counts["correct_unknown"] += ok
    counts["pass"] += ok
    counts[row["condition"]] += ok
    counts["attempts"] += 1
    verdict = trace["verdict"]
    assert (verdict["passed"], verdict["reward"]) == (ok, float(ok)), trace["id"]


def audit(folder: Path) -> Counter:
    if not __debug__:
        raise SystemExit("Run the audit with assertions enabled")
    meta = folder / "run.json"
    if not meta.exists():
        meta = folder / "summary.json"
    run = json.loads(meta.read_text())
    key = "train" if "train_file" in run else "data"
    file = run[f"{key}_file"]
    assert sha256(file) == run[f"{key}_sha256"]
    rows = {r["id"]: r for r in read_rows(file)}
    counts = Counter()
    traces = list(map(json.loads, (folder / "traces.jsonl").read_text().splitlines()))
    samples = run.get("samples", 1)
    assert Counter(t["id"] for t in traces) == {
        key: samples * run.get("epochs", 1) for key in rows
    }
    for trace in traces:
        check(rows[trace["id"]], trace, counts)
    if "samples" in run:
        assert len(run["groups"]) * samples == len(traces)
        for i, group in enumerate(run["groups"]):
            batch = traces[i * samples : (i + 1) * samples]
            for j, t in enumerate(batch):
                assert (t["id"], t["epoch"], t["attempt"]) == (
                    group["id"],
                    group["epoch"],
                    j,
                )
            assert group["rewards"] == [t["verdict"]["reward"] for t in batch]
            assert group["generated_tokens"] == sum(
                len(g["ids"]) for t in batch for g in t["turns"][0]["generations"]
            )
            mixed = len(set(group["rewards"])) > 1
            counts["mixed"] += mixed
            counts["generated"] += group["generated_tokens"]
            if run["method"] == "grpo":
                assert (group["grad_norm"] is not None) == mixed
        if run["method"] == "grpo":
            assert run["steps"] == counts["mixed"]
        counts["sampling_s"] = round(sum(g["rollout_seconds"] for g in run["groups"]))
        counts["total_s"] = round(run["seconds"])
    else:
        assert counts["pass"] == run["passed"]
    return counts


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass one or more sample, GRPO or evaluation directories")
    for directory in sys.argv[1:]:
        path = Path(directory)
        print(path.name, dict(audit(path)))
