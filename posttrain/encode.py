"""Turn a conversation into token IDs and loss labels."""

IGNORE = -100  # The loss function skips positions with this label.


def encode(
    tokenizer,
    row: dict,
    max_length: int,
    template_args: dict | None = None,
    stops: set[int] | None = None,
    only_last: bool = False,
) -> tuple[list[int], list[int]]:
    """Return token IDs and labels. Only the assistant turns after the last user message keep a label.

    `only_last` keeps a label on the last message alone. DPO compares two replies to one prompt,
    and the tool calls before the reply are part of that prompt.

    Earlier turns are context. Several current templates render an old assistant turn differently
    from the newest one, so give a conversation with several user questions as one row per question.
    `stops` are the tokens that end a turn at generation; the default is the tokenizer's EOS token.
    """
    stops = stops or {tokenizer.eos_token_id}
    messages, tools = row["messages"], row.get("tools")
    last_user = max(
        (i for i, m in enumerate(messages) if m["role"] == "user"), default=-1
    )

    def render(turns: list[dict], generate: bool = False) -> list[int]:
        return tokenizer.apply_chat_template(
            turns,
            tools=tools,
            tokenize=True,
            add_generation_prompt=generate,
            return_dict=False,
            **(template_args or {}),
        )

    ids = render(messages)
    if len(ids) > max_length:
        raise SystemExit(
            f"{row['id']} has {len(ids)} tokens, above --max-length {max_length}. "
            "Raise the limit, shorten the example or remove it."
        )
    labels = [IGNORE] * len(ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or index < last_user:
            continue
        if only_last and index != len(messages) - 1:
            continue
        prefix = render(messages[:index], generate=True)
        start = len(prefix)
        through = render(messages[: index + 1])
        if (
            ids[: len(through)] != through
            or through[:start] != prefix
            or start >= len(through)
        ):
            raise SystemExit(
                f"{row['id']}: this chat template renders the start of a conversation differently "
                "from the same messages inside a longer one, so assistant turns cannot be located."
            )
        stop = len(through)
        # Templates often add a newline after the end-of-turn token. The model never generates it.
        ends = [i for i in range(start, len(through)) if through[i] in stops]
        if ends:
            stop = ends[-1] + 1
        labels[start:stop] = ids[start:stop]
    if all(label == IGNORE for label in labels):
        raise SystemExit(f"{row['id']} has no assistant turn after its last user turn")
    return ids, labels


def scored_text(tokenizer, ids: list[int], labels: list[int]) -> list[str]:
    """Decode each run of scored tokens, so a person can read what the model is trained to write."""
    spans, current = [], []
    for token, label in zip(ids, labels, strict=True):
        if label == IGNORE:
            if current:
                spans.append(tokenizer.decode(current))
                current = []
        else:
            current.append(token)
    if current:
        spans.append(tokenizer.decode(current))
    return spans
