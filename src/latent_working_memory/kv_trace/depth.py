"""两个独立排列给出四个反事实世界。固定每层预算与每个位置的 KV 副本数，改变可读层。"""

import argparse
import json
from itertools import chain
from pathlib import Path
import random
import time

import torch

from .ledger import COLORS
from .runtime import finish, prefill, read, start

NAMES = """Alice Bob Adam Ann James Jack John David Paul Michael Mary Louis Thomas Susan Robert Emma
Joseph George Maria Chris Kevin Mark Alex Laura Tim Tony Elizabeth Sarah Lisa Jane Daniel Henry
Richard Kate Charles Andrew Tom Martin Frank William Edward Steven Ben Bill Emily Jason Pat Peter
Josh Anna Eric Dave Carl Nick Alan Roger Anthony Joe Patrick Rose Sam Jennifer Ryan Andy""".split()
OFFICES = """London Paris Berlin Boston Miami Chicago Seattle Austin Dallas Houston Denver York
Washington Texas Colorado California Florida Canada France Italy Spain Sweden India China Japan
Russia Egypt Germany Toronto Mexico Europe Asia Africa America Brazil Australia England Scotland
Argentina Georgia Kansas Arizona Israel Ohio Singapore Pakistan Iran Phoenix Philadelphia
Virginia Atlanta USA""".split()
MASCOTS = "cat dog horse mouse wolf bear lion fish bird cow pig duck deer chicken snake bat bull sheep dragon ant rat crow".split()


READOUTS = {
    "bare": {"color": "", "office": ""},
    "sentence": {"color": "The badge color is", "office": "The assigned office is"},
    "label": {"color": "Color:", "office": "Office:", "mascot": "Mascot:"},
    "hybrid": {"color": "", "office": "The assigned office is"},
}


def generate(tokenizer, index, seed, records, order, readout=None, target="color"):
    rng = random.Random(seed + index)
    names = rng.sample(NAMES, records)
    offices = rng.sample(OFFICES, records)
    candidates = COLORS if target == "color" else MASCOTS
    values_b = rng.choices(candidates, k=records)
    values_b[:2] = rng.sample(candidates, 2)
    first, second = rng.sample(range(records), records), rng.sample(range(records), records)
    sep = " -> " if target == "color" else ": "
    a = [f" {names[i]}{sep}{offices[i]};" for i in first]
    b = [f" {offices[i]}{sep}{values_b[i]};" for i in second]
    header = (
        "Use these two lists. One assigns a person to an office, the other assigns "
        "each office a badge color. Everyone wears their office's color. Lists:"
    )
    end = " End of lists.\n\n"
    queries = {
        "chain": f"What is {names[0]}'s badge color? Reply with only the lowercase color.",
        "person": f"Which office is {names[0]} assigned to? Reply with only the office name.",
        "office": f"What is the badge color for the {offices[0]} office? Reply with only the lowercase color.",
    }
    if readout:
        queries["other"] = (
            f"What is the badge color for the {offices[1]} office? Reply with only the lowercase color."
        )
    if target == "mascot":
        header = (
            "The company lists each employee with their office and each office with its animal mascot. "
            "Staff use their own office's mascot. Directory:"
        )
        end = " End of directory.\n\n"
        queries = {
            "chain": f"Which animal is {names[0]}'s mascot? Give just the animal in lowercase.",
            "person": f"Name the office where {names[0]} works. Give just the office name.",
            "office": f"Which animal is the mascot of the {offices[0]} office? Give just the animal in lowercase.",
            "other": f"Which animal is the mascot of the {offices[1]} office? Give just the animal in lowercase.",
        }
    body = "".join(a + b if order == "ab" else b + a)
    questions, starts = {}, []
    for name, query in queries.items():
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": header + body + end + query}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if readout:
            text += READOUTS[readout]["office" if name == "person" else target]
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offset = text.index(body)
        cut = enc.char_to_token(offset + len(body) + 1)
        questions[name] = enc.input_ids[cut:]
        if name == "chain":
            starts = [enc.char_to_token(offset + 1), cut]
            words = enc.input_ids[:cut]
        elif enc.input_ids[:cut] != words:
            raise ValueError("不同问题对应的前缀不一致")
    begin, finish_at = starts
    width, remainder = divmod(finish_at - begin, 2 * records)
    if remainder:
        raise ValueError("两张表的行长不一致")
    spans = [begin, begin + width * records]
    if order == "ba":
        spans.reverse()
    # A 交换两个人名，B 交换两个末跳答案。所有文本 token 的多重集合保持不变。
    ai = [spans[0] + first.index(i) * width for i in (0, 1)]
    bi = [spans[1] + second.index(i) * width + width - 2 for i in (0, 1)]
    for locations, values in [(ai, names), (bi, values_b)]:
        if any(
            tokenizer.decode([words[p]]).strip() != v
            for p, v in zip(locations, values[:2], strict=True)
        ):
            raise ValueError(f"条目与单 token 位置不匹配 {locations} {values[:2]}")
    worlds = []
    for swap_a, swap_b in [(False, False), (False, True), (True, False), (True, True)]:
        ids = words.copy()
        for change, (i, j) in [(swap_a, ai), (swap_b, bi)]:
            if change:
                ids[i], ids[j] = ids[j], ids[i]
        worlds.append(ids)
    labels = {}
    for key, values in [(target, values_b), ("office", offices)]:
        stem = READOUTS[readout][key] if readout else ""

        def label_tokens(word):
            if not stem:
                return tokenizer.encode(word, add_special_tokens=False)
            tokens = tokenizer.encode(stem + " " + word, add_special_tokens=False)
            if tokens[:-1] != tokenizer.encode(stem, add_special_tokens=False):
                raise ValueError(f"补全词需要单 token {word}")
            return tokens[-1:]

        encoded = [label_tokens(word) for word in values[:2]]
        if any(len(tokens) != 1 for tokens in encoded):
            raise ValueError(f"候选答案须为单 token {values[:2]}")
        labels[key] = [tokens[0] for tokens in encoded]
    row = {
        "id": index,
        "names": names[:2],
        "offices": offices[:2],
        target + "s": values_b[:2],
        "a_positions": ai,
        "b_positions": bi,
        "prefix": begin,
        "width": width,
        "table_tokens": width * records,
        "results": {},
    }
    return row, worlds, questions, labels


def tables(model, tokens, first_size, table_size, order, separate):
    split = first_size + table_size
    if separate:
        # 独立预填两张表。两次均保留同一系统开头和实际位置，禁止表之间提前传递信息。
        left = prefill(model, tokens[:, :split])
        positions = torch.cat((torch.arange(first_size), torch.arange(split, tokens.size(1)))).to(
            tokens.device
        )
        right = prefill(
            model, tokens.index_select(1, positions), positions.expand(tokens.size(0), -1)
        )
        full = [
            tuple(
                torch.cat((x, y[:, :, first_size:]), 2)
                for x, y in zip(layer_a, layer_b, strict=True)
            )
            for layer_a, layer_b in zip(left, right, strict=True)
        ]
    else:
        full = prefill(model, tokens)
    first = [tuple(x[:, :, :split] for x in layer) for layer in full]
    second = [
        tuple(torch.cat((x[:, :, :first_size], x[:, :, split:]), 2) for x in layer)
        for layer in full
    ]
    if order == "ba":
        first, second = second, first
    return full, first, second


def schedules(a, b):
    layers = len(a)
    if layers % 4:
        raise ValueError("分四段的对照要求层数为 4 的倍数")
    sources = {"A": a, "B": b}
    for pattern in ["AAAA", "BBBB", "AABB", "BBAA", "ABAB", "BABA", "ABBA", "BAAB"]:
        yield pattern, [sources[pattern[4 * i // layers]][i] for i in range(layers)]
    for off in (0, 1):
        yield f"alternate{off}", [(a, b)[(i + off) % 2][i] for i in range(layers)]
        h = a[0][0].shape[1]
        mask = (torch.arange(h, device="cuda") % 2 == off)[None, :, None, None]
        yield (
            f"heads{off}",
            [
                tuple(torch.where(mask, x, y) for x, y in zip(la, lb, strict=True))
                for la, lb in zip(a, b, strict=True)
            ],
        )


def measure(tokenizer, model, examples, order, separate):
    rows, worlds, queries, labels = zip(*examples, strict=True)
    tokens = torch.tensor(worlds, device="cuda").flatten(0, 1)
    length = tokens.size(1)
    questions = {
        k: torch.tensor([q[k] for q in queries], device="cuda").repeat_interleave(4, dim=0)
        for k in queries[0]
    }
    full, a, b = tables(model, tokens, rows[0]["prefix"], rows[0]["table_tokens"], order, separate)
    candidates = {
        k: torch.tensor([lab[k] for lab in labels], device="cuda").repeat_interleave(4, dim=0)
        for k in labels[0]
    }
    predictions = {}
    signs = torch.tensor([1, -1, -1, 1], device="cuda")
    for name, past in chain([("full", full)], schedules(a, b)):
        group = {}
        for task, q in questions.items():
            logits = read(model, past, q, length)
            group[task] = logits.argmax(1).view(-1, 4)
            if task == "chain":
                score = logits.gather(1, candidates["color"])
                group["margins"] = (score[:, 0] - score[:, 1]).view(-1, 4) * signs
        predictions[name] = group
    for name, group in predictions.items():
        vals = {k: v.tolist() for k, v in group.items()}
        for i, row in enumerate(rows):
            margins = vals["margins"][i]
            c, d = row["colors"]
            u, v = [word.lower() for word in row["offices"]]
            correct = {"chain": [c, d, d, c], "person": [u, u, v, v], "office": [c, d, c, d]}
            outputs = {
                task: [tokenizer.decode([token]).lower().strip() for token in vals[task][i]]
                for task in correct
            }
            acc = {
                task: sum(x == y for x, y in zip(outputs[task], truth, strict=True)) / 4
                for task, truth in correct.items()
            }
            row["results"][name] = {
                **acc,
                "all_four": acc["chain"] == 1,
                "prefer_four": min(margins) > 0,
                "interaction": sum(margins) / 4,
                "margins": margins,
                "outputs": outputs,
                "slots": length if name == "full" else length - row["table_tokens"],
            }
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=["ab", "ba"], required=True)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--records", type=int, default=24)
    parser.add_argument("--pairs", type=int, default=96, help="两次独立交换形成的四元组数")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--seed", type=int, default=50001)
    args = parser.parse_args()
    settings = {"study": "depth", **{k: v for k, v in vars(args).items() if k != "output"}}
    t0 = time.monotonic()
    tokenizer, model = start(args.output, settings)
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != list(range(len(rows))):
        raise ValueError("已有结果顺序错误")
    with path.open("a") as out:
        for i in range(len(rows), args.pairs, args.batch):
            examples = [
                generate(tokenizer, j, args.seed, args.records, args.order)
                for j in range(i, min(i + args.batch, args.pairs))
            ]
            for row in measure(tokenizer, model, examples, args.order, args.separate):
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i == 0 or len(rows) % 24 == 0:
                print(
                    f"{len(rows)}/{args.pairs} quartets, {time.monotonic() - t0:.1f}s", flush=True
                )
    finish(args.output, rows, args.pairs, t0)


if __name__ == "__main__":
    main()
