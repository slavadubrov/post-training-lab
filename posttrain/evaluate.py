"""Generate complete answers, grade them, and compare two versions case by case."""

import json
import math
from decimal import Decimal
from pathlib import Path

from .data import read_rows, save_json, sha256, write_rows
from .models import load
from .rollout import responder, run_row
from .tasks import load_task


def summarize(traces: list[dict]) -> dict:
    seconds = sorted(trace["seconds"] for trace in traces)
    failed = [t for t in traces if not t["verdict"]["passed"]]
    reasons: dict[str, int] = {}
    for trace in failed:
        for reason in trace["verdict"]["reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "cases": len(traces),
        "groups": len({trace["group"] for trace in traces}),
        "passed": len(traces) - len(failed),
        "cases_with_critical_error": sum(
            bool(t["verdict"]["critical"]) for t in traces
        ),
        "mean_reward": sum(t["verdict"]["reward"] for t in traces) / len(traces),
        "failure_reasons": dict(sorted(reasons.items())),
        "seconds_p50": seconds[math.ceil(0.50 * len(seconds)) - 1],
        "seconds_p95": seconds[math.ceil(0.95 * len(seconds)) - 1],
    }


def run(args) -> tuple[list[dict], dict]:
    """Answer every row of `args.data` and return the traces and the run record."""
    rows = read_rows(args.data)
    task = load_task(args.task)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose a new --out for each run.")
    tokenizer, model, info = load(
        args.model,
        args.device,
        revision=args.revision,
        adapter=args.adapter,
        four_bit=args.four_bit,
    )
    out.mkdir(parents=True)
    traces = []
    with (out / "traces.jsonl").open("w") as stream:
        for row in rows:
            respond = responder(
                tokenizer,
                model,
                info["device"],
                tools=task.tools(row),
                template_args=args.template_args,
                max_new_tokens=args.max_new_tokens,
            )
            trace = run_row(row, task, respond, args.variant)
            traces.append(trace)
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
            stream.flush()
            verdict = trace["verdict"]
            print(
                f"{row['id']}: {'pass' if verdict['passed'] else 'FAIL ' + ' '.join(verdict['reasons'])}"
                f" ({trace['seconds']:.1f}s)",
                flush=True,
            )
    record = {
        "runtime": info,
        "data_file": args.data,
        "data_sha256": sha256(args.data),
        "task": args.task,
        "variant": args.variant,
        "template_args": args.template_args,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
    }
    return traces, record


def evaluate(args) -> None:
    traces, record = run(args)
    summary = {**summarize(traces), **record}
    save_json(Path(args.out) / "summary.json", summary)
    print(
        f"\npassed {summary['passed']} of {summary['cases']} "
        f"({summary['groups']} groups), {summary['cases_with_critical_error']} with a critical error"
    )


def answers(args) -> None:
    """Write the conversations that passed the grader as training rows.

    With a large model this is the data step of distillation: the teacher answers,
    the grader checks, and the answers that pass become the student's training set.
    """
    traces, record = run(args)
    task = load_task(args.task)
    by_id = {row["id"]: row for row in read_rows(args.data)}
    rows = [
        {
            "id": trace["id"],
            "group": trace["group"],
            "messages": trace["messages"],
            "tools": task.tools(by_id[trace["id"]]),
        }
        for trace in traces
        if trace["verdict"]["passed"]
    ]
    save_json(Path(args.out) / "summary.json", {**summarize(traces), **record})
    if not rows:
        raise SystemExit("No answer passed the grader, so no training row was written")
    write_rows(Path(args.out) / "rows.jsonl", rows)
    print(f"\nkept {len(rows)} of {len(traces)} conversations as training rows")


def candidates(args) -> None:
    """Write several sampled replies to each row: the raw material for preference pairs.

    A row holds `messages` that end before the reply. A sample that calls a tool or
    reaches the token limit is dropped.
    """
    from transformers import set_seed

    rows = read_rows(args.data)
    task = load_task(args.task)
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} already exists. Choose a new --out.")
    tokenizer, model, info = load(
        args.model, args.device, revision=args.revision, adapter=args.adapter
    )
    set_seed(args.seed)
    written = []
    for row in rows:
        respond = responder(
            tokenizer,
            model,
            info["device"],
            tools=task.tools(row),
            template_args=args.template_args,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        replies = []
        for _ in range(args.samples):
            output = respond(row["messages"])
            content, calls = output.get("parsed") or ("", [])
            if content and not calls and not output["error"]:
                replies.append(content)
        written.append({**row, "candidates": replies})
        print(f"{row['id']}: {len(replies)} replies", flush=True)
    write_rows(args.out, written)


def paired(
    control: dict[str, dict], candidate: dict[str, dict]
) -> dict[str, list[str]]:
    """Sort the cases both versions answered into four outcomes."""
    if control.keys() != candidate.keys():
        raise SystemExit("The two runs did not answer the same cases")
    outcomes: dict[str, list[str]] = {
        "both pass": [],
        "fixed": [],
        "broken": [],
        "both fail": [],
    }
    for case in control:
        before, after = control[case]["passed"], candidate[case]["passed"]
        key = (
            "both pass"
            if before and after
            else "fixed"
            if after
            else "broken"
            if before
            else "both fail"
        )
        outcomes[key].append(case)
    return outcomes


def decide(
    candidate: dict[str, dict],
    controls: list[dict[str, dict]],
    *,
    min_pass_rate: float | None,
    min_gain: int | None,
    no_critical: bool,
) -> dict[str, bool]:
    """Apply an acceptance rule written before the test. Every part must hold."""
    passed = sum(v["passed"] for v in candidate.values())
    best = max(sum(v["passed"] for v in control.values()) for control in controls)
    checks = {}
    if min_pass_rate is not None:
        if not 0 <= min_pass_rate <= 1:
            raise SystemExit("--min-pass-rate must be between 0 and 1")
        required = math.ceil(Decimal(str(min_pass_rate)) * len(candidate))
        checks[f"passes at least {required}"] = passed >= required
    if min_gain is not None:
        checks[f"at least {min_gain} more than the best control"] = (
            passed - best >= min_gain
        )
    if no_critical:
        checks["no critical error"] = not any(v["critical"] for v in candidate.values())
    return checks


def verdicts(directory: str) -> dict[str, dict]:
    lines = (Path(directory) / "traces.jsonl").read_text().splitlines()
    cases = json.loads((Path(directory) / "summary.json").read_text())["cases"]
    if not lines or len(lines) != cases:
        raise SystemExit(
            f"{directory}: expected {cases} cases, found {len(lines)} traces"
        )
    results = {}
    for trace in map(json.loads, lines):
        case = trace.get("id")
        if not isinstance(case, str) or not case.strip() or case in results:
            raise SystemExit(f"{directory}: missing or duplicate trace id")
        results[case] = trace["verdict"]
    return results


def data_hash(directory: str) -> str:
    return json.loads((Path(directory) / "summary.json").read_text())["data_sha256"]


def compare(args) -> None:
    candidate = verdicts(args.candidate)
    if any(data_hash(d) != data_hash(args.candidate) for d in args.control):
        raise SystemExit("The runs answered different data files")
    controls = [verdicts(directory) for directory in args.control]
    report: dict = {
        "candidate": args.candidate,
        "candidate_passed": sum(v["passed"] for v in candidate.values()),
        "cases": len(candidate),
        "controls": [],
    }
    print(f"{args.candidate}: passed {report['candidate_passed']} of {len(candidate)}")
    for directory, control in zip(args.control, controls, strict=True):
        outcomes = paired(control, candidate)
        report["controls"].append(
            {
                "control": directory,
                "control_passed": sum(v["passed"] for v in control.values()),
                "outcomes": outcomes,
            }
        )
        print(f"\nagainst {directory}:")
        for name, cases in outcomes.items():
            print(f"  {name}: {len(cases)}")
        if outcomes["broken"]:
            print(f"  broken cases: {' '.join(outcomes['broken'])}")
    checks = decide(
        candidate,
        controls,
        min_pass_rate=args.min_pass_rate,
        min_gain=args.min_gain,
        no_critical=args.no_critical,
    )
    if checks:
        report["rule"] = checks
        report["accepted"] = all(checks.values())
        print()
        for name, holds in checks.items():
            print(f"  {'ok  ' if holds else 'FAIL'} {name}")
        print(f"\n{'ACCEPT' if report['accepted'] else 'KEEP THE CONTROL'}")
    if args.out:
        save_json(args.out, report)
