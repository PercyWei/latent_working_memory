"""将 MuSiQue 正文和问题置于用户消息内，整段原文按全局因果注意力预填。"""

from benchmarks.documents import PreparedQuestion

from .locomo import load_adapter as load_document_adapter


def _encode_document(history, questions, builder):
    question, = questions
    parts = builder.parts()
    encode = builder.tokenizer.encode
    # 与独立 QA 评估一样分三段编码，正文末尾的空行也属于正文。
    prefix = encode(parts.prefix + "Context:\n", add_special_tokens=False)
    prefix.extend(encode(history, add_special_tokens=False))
    suffix = encode(question.prompt.removeprefix(history) + parts.suffix, add_special_tokens=False)
    return prefix, [PreparedQuestion(question, suffix)]


def load_adapter(settings):
    adapter = load_document_adapter(
        settings, prefill_chunk_size=settings["prefill_chunk_size"],
        encode_document=_encode_document,
    )
    # 与 Stage B 一致，基座模型和 tokenizer 声明的结束 token 都能停止生成。
    eos = adapter.model.generation_config.eos_token_id
    stops = eos if isinstance(eos, (list, tuple)) else (eos,)
    adapter.generation.eos_token_id = sorted({
        token for token in (*stops, adapter.tokenizer.eos_token_id) if isinstance(token, int)
    })
    return adapter
