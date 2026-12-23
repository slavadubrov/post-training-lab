"""Let a model answer a row: generate, run the tools it calls, and repeat until it replies."""

import json
import re
import time
from collections.abc import Callable

from .models import stop_ids

CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
# Qwen3.5 writes a call as <function=name> with one <parameter=key> block per argument.
FUNCTION = re.compile(r"\s*<function=([\w.-]+)>\n(.*)</function>\s*", re.DOTALL)
PARAMETER = re.compile(r"<parameter=(\w+)>\n(.*?)\n</parameter>\n", re.DOTALL)
LIMITS = {"max_generations": 8, "max_tool_calls": 6}


def cast(calls: list[dict], tools: list[dict] | None) -> list[dict]:
    """Text formats give every argument as a string. Read it as the type the tool declares."""
    schemas = {
        tool["function"]["name"]: tool["function"]["parameters"].get("properties", {})
        for tool in tools or []
    }
    for call in calls:
        if not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
            raise TypeError("Invalid tool name or arguments")
        for key, value in call["arguments"].items():
            declared = schemas.get(call["name"], {}).get(key, {}).get("type")
            if isinstance(value, str) and declared not in (None, "string"):
                try:
                    call["arguments"][key] = json.loads(value)
                except ValueError:
                    pass  # The tool reports the wrong type to the model.
    return calls


def parse(text: str) -> tuple[str, list[dict]]:
    """Split model output into reply text and tool calls.

    Reads `<tool_call>` blocks whose body is JSON (`{"name": ..., "arguments": {...}}`)
    or the Qwen3.5 `<function=name>` form. Other formats need the tokenizer's own parser.
    """
    content = CALL.sub("", text).strip()
    if "<tool_call" in content or "</tool_call" in content:
        raise ValueError("Unbalanced tool-call markers")
    calls = []
    for part in CALL.findall(text):
        function = FUNCTION.fullmatch(part)
        if function and not PARAMETER.sub("", function[2]).strip():
            calls.append(
                {"name": function[1], "arguments": dict(PARAMETER.findall(function[2]))}
            )
            continue
        try:
            call = json.loads(part)
            calls.append({"name": call["name"], "arguments": call["arguments"]})
        except (ValueError, KeyError, TypeError):
            raise ValueError("Unreadable tool call") from None
    if not calls and not content:
        raise ValueError("Empty assistant response")
    return content, calls


def responder(
    tokenizer,
    model,
    device: str,
    *,
    tools: list[dict] | None,
    template_args: dict | None = None,
    max_new_tokens: int = 192,
    temperature: float = 0.0,
    on_policy: bool = False,
) -> Callable[[list[dict]], dict]:
    """Return a function that writes the next assistant message for a list of messages.

    The default is greedy decoding. A temperature above zero samples, which
    reward-based training needs to get several different answers to one input.
    """
    import torch

    stops = stop_ids(tokenizer, model)

    def respond(messages: list[dict]) -> dict:
        batch = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **(template_args or {}),
        ).to(device)
        length = batch["input_ids"].shape[1]
        sampling = (
            {"do_sample": True, "temperature": temperature}
            if temperature > 0
            else {"do_sample": False}
        )
        if on_policy:
            # The gradient uses the model's unfiltered token probabilities.
            sampling = {
                "do_sample": True,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "typical_p": 1.0,
            }
        with torch.inference_mode():
            output = model.generate(
                **batch,
                **sampling,
                num_beams=1,
                repetition_penalty=1.0,
                max_new_tokens=max_new_tokens,
                eos_token_id=sorted(stops),
                pad_token_id=tokenizer.pad_token_id,
            )
        ids = output[0, length:].tolist()
        stopped = bool(ids) and ids[-1] in stops
        text = tokenizer.decode(ids[:-1] if stopped else ids, skip_special_tokens=False)
        result = {
            "raw": tokenizer.decode(ids, skip_special_tokens=False),
            # With reasoning on, the answer is the text after the closing tag.
            "text": text.rpartition("</think>")[2].strip(),
            "ids": ids,
            "input_tokens": length,
            "error": None if stopped else "generation_token_limit",
        }
        if on_policy:
            result["prompt_ids"] = batch["input_ids"][0].tolist()
        if getattr(tokenizer, "response_template", None):
            # The tokenizer knows this model's output format.
            message = tokenizer.parse_response(
                ids, prefix=batch["input_ids"][0].tolist(), tools=tools
            )
            result["parsed"] = (
                (message.get("content") or "").strip(),
                [call["function"] for call in message.get("tool_calls") or []],
            )
        else:
            try:
                content, calls = parse(result["text"])
                result["parsed"] = (content, cast(calls, tools))
            except (ValueError, TypeError) as exc:
                result["error"] = result["error"] or f"malformed_output: {exc}"
        return result

    return respond


def run_row(row: dict, task, respond: Callable[[list[dict]], dict], variant=None):
    """Play the row's user turns against the model and return the graded trace.

    The conversation starts with the task's opening messages and the row's own `messages`
    without a final assistant message, which is the reference answer. Each entry of the
    row's `turns` is then one more user message.
    """
    start = time.perf_counter()
    history = task.start(row, variant)
    messages = list(row.get("messages") or [])
    if messages and messages[-1]["role"] == "assistant":
        messages.pop()
    history += messages
    # None means: answer the conversation as it stands, without a new user message.
    pending: list[str | None] = list(row.get("turns") or [])
    if messages:
        pending.insert(0, None)
    turns: list[dict] = []
    generations = tool_calls = 0
    for question in pending:
        turn_start = time.perf_counter()
        if question is not None:
            history.append({"role": "user", "content": question})
        turn: dict = {
            "user": question,
            "calls": [],
            "generations": [],
            "reply": "",
            "error": None,
        }
        turns.append(turn)
        for _ in range(LIMITS["max_generations"] - generations):
            model_start = time.perf_counter()
            output = respond(history)
            parsed = output.pop("parsed", None)
            output["seconds"] = time.perf_counter() - model_start
            turn["generations"].append(output)
            generations += 1
            if output["error"]:
                turn["error"] = output["error"]
                break
            content, calls = parsed or parse(output["text"])
            assistant: dict = {"role": "assistant", "content": content}
            if not calls:
                turn["reply"] = content
                history.append(assistant)
                break
            if tool_calls + len(calls) > LIMITS["max_tool_calls"]:
                turn["error"] = "tool_call_limit"
                break
            if len(calls) > 1:
                output["parallel_calls"] = len(calls)
            assistant["tool_calls"] = [
                {"type": "function", "function": call} for call in calls
            ]
            history.append(assistant)
            for call in calls:
                result = task.call_tool(row, call["name"], call["arguments"])
                tool_calls += 1
                turn["calls"].append({**call, "result": result})
                history.append(
                    {
                        "role": "tool",
                        "name": call["name"],
                        "content": json.dumps(
                            result,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            sort_keys=True,
                        ),
                    }
                )
        else:
            turn["error"] = "generation_limit"
        turn["seconds"] = time.perf_counter() - turn_start
        if turn["error"]:
            break
    return {
        "id": row["id"],
        "group": row["group"],
        "turns": turns,
        "messages": history,
        "verdict": task.grade(row, turns),
        "seconds": time.perf_counter() - start,
    }
