"""使用 v3.3.1 的逐题输入，整段原文按全局因果注意力预填。"""

from benchmarks.documents import PreparedQuestion
from latent_working_memory.v3_3_1.evaluation.qa import extended_context_qa_ids
from latent_working_memory.v3_3_1.training.samples import chat_prompt

from .locomo import load_adapter as load_document_adapter


def load_adapter(settings):
    def encode_document(context, questions, builder, model_window):
        question, = questions
        if settings["input_variant"] == "official":
            prompt = chat_prompt(builder.tokenizer, question.prompt)
            ids = builder.tokenizer.encode(context, add_special_tokens=False)
            if len(ids) > settings["max_tokens"]:
                raise ValueError(f"{question.id}: all official paragraphs must fit the context budget")
            prefix, suffix = prompt["system_ids"] + ids, prompt["question_ids"]
        else:
            prefix, suffix = extended_context_qa_ids(
                context.row, builder.tokenizer, context.index, settings["seed"],
            )
        length = len(prefix) + len(suffix)
        if length + question.max_new_tokens > model_window:
            raise ValueError(
                f"{question.id}: prompt ({length}) + generation budget "
                f"({question.max_new_tokens}) exceeds limit {model_window}"
            )
        return prefix, [PreparedQuestion(question, suffix)]

    adapter = load_document_adapter(
        settings, prefill_chunk_size=settings["prefill_chunk_size"], encode_document=encode_document,
    )
    # 与 Stage B 一致，基座模型和 tokenizer 声明的结束 token 都能停止生成。
    eos = adapter.model.generation_config.eos_token_id
    stops = eos if isinstance(eos, (list, tuple)) else (eos,)
    adapter.generation.eos_token_id = sorted({
        token for token in (*stops, adapter.tokenizer.eos_token_id) if isinstance(token, int)
    })
    return adapter
