"""在读题、固定后缀和预测答案三个阶段独立改变文档的 KV 选位。"""

import torch
from transformers import DynamicCache

from latent_working_memory.prompts import QAInputBuilder, qa_input_format
from .decoding import greedy_ids, position_ids
from .short_read import greedy_ids as compact_ids
from .demand import gather_heads, prepare
from .localize import index_sets
from .musique import SHORT, SYSTEM_PROMPT, qa_parser, record, run_qa


def instruction_ids(tokenizer):
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer), SYSTEM_PROMPT)
    text = builder.render("Question: Which city?" + SHORT)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    cut = enc.char_to_token(text.rindex(SHORT) + 1)
    return enc.input_ids[cut:]


def append_states(model, base, mask, tokens, valid, lengths):
    output = model.model(
        input_ids=tokens,
        attention_mask=torch.cat((mask, valid), 1),
        position_ids=lengths[:, None] + position_ids(valid),
        past_key_values=DynamicCache(base),
        use_cache=True,
    )
    n = tokens.size(1)
    return [
        (layer.keys[:, :, -n:].clone(), layer.values[:, :, -n:].clone())
        for layer in output.past_key_values.layers
    ]


def join(*states):
    return [
        tuple(torch.cat(parts, dim=2) for parts in zip(*layer, strict=True))
        for layer in zip(*states, strict=True)
    ]


def evaluate(tokenizer, model, batch, limit, seed):
    rows, cache, mask, q, qm, lengths, start, eligible, _, score = prepare(model, batch)
    head, roll, _ = index_sets(score, eligible, 64)
    tail = torch.tensor(instruction_ids(tokenizer), device=q.device)
    if q.size(1) <= len(tail) or (q[:, -len(tail) :] != tail).any():
        raise ValueError("固定指令或模板尾部发生改变")
    question, question_mask = q[:, : -len(tail)], qm[:, : -len(tail)]
    prompt, prompt_mask = q[:, -len(tail) : -1], qm[:, -len(tail) : -1]
    middle = lengths + question_mask.sum(1)
    final = lengths + qm.sum(1) - 1
    if (middle <= lengths).any() or (eligible.sum(1) < 64).any():
        raise ValueError("问题或正文过短")
    states = {"F": cache, "Z": gather_heads(cache, start)}
    visible = {"F": mask, "Z": mask.new_ones((len(rows), start.size(-1)))}
    for name, idx in [("N", head), ("R", roll)]:
        states[name] = gather_heads(cache, torch.cat((start, idx), -1))
        visible[name] = mask.new_ones((len(rows), start.size(-1) + 64))
    for row, n in zip(rows, question_mask.sum(1).tolist(), strict=True):
        row["q_tokens"] = n
        row["instruction_tokens"] = len(tail) - 1

    def answer(name, past, seen):
        read = greedy_ids if name == "FFF" else compact_ids
        tokens, done = read(model, past, seen, q[:, -1:], qm[:, -1:], final, limit)
        texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in texts], done, seen.sum(1).tolist())
        for row, answer_ids in zip(rows, tokens, strict=True):
            row["results"][name]["first_id"] = answer_ids[0]

    # 最后一个模板词元始终用第三段的状态计算，不传递首个答案或其预测。
    for first, options in {
        "N": {"N": "NRZ", "R": "NR"},
        "R": {"N": "NR", "R": "NRZ"},
        "F": {"F": "FNRZ", "Z": "Z"},
        "Z": {"Z": "Z", "F": "Z"},
    }.items():
        q_state = append_states(
            model, states[first], visible[first], question, question_mask, lengths
        )
        for second, choices in options.items():
            i_state = append_states(
                model,
                join(states[second], q_state),
                torch.cat((visible[second], question_mask), 1),
                prompt,
                prompt_mask,
                middle,
            )
            for last in choices:
                seen = torch.cat((visible[last], question_mask, prompt_mask), 1)
                answer(first + second + last, join(states[last], q_state, i_state), seen)
            if first + second == "FF":
                answer(
                    "FFZ_question",
                    join(states["Z"], q_state),
                    torch.cat((visible["Z"], question_mask), 1),
                )
                answer(
                    "FFZ_instruction",
                    join(states["Z"], i_state),
                    torch.cat((visible["Z"], prompt_mask), 1),
                )
    return rows


@torch.inference_mode()
def main():
    args = qa_parser().parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        raise ValueError("分阶段干预使用短回答和 32 token 上限")
    args.budget = 64
    run_qa(args, "phase-assignment", evaluate)


if __name__ == "__main__":
    main()
