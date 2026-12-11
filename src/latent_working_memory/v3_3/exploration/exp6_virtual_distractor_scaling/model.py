"""训练 ICAE Writer 和可选 Reader LoRA，直接读取原始记忆槽。"""

from ..exp5_antibias_projector.model import AdapterICAE, _load_icae
from .mask import build_vds_attention_mask


class VDSICAE(AdapterICAE):
    def __init__(self, icae, train_mode="joint_unfreeze", reader_lora_r=16, reader_lora_alpha=32):
        if train_mode not in {"encoder_only", "joint_unfreeze"}:
            raise ValueError(f"unsupported VDS train mode: {train_mode}")
        super().__init__(icae, train_mode, reader_lora_r, reader_lora_alpha)
        self._base.config._attn_implementation = "sdpa"
        self.train()

    @classmethod
    def from_pretrained(
        cls, model_path, base_checkpoint, device="cuda", train_mode="joint_unfreeze",
        reader_lora_r=16, reader_lora_alpha=32,
    ):
        icae = _load_icae(model_path, base_checkpoint, device)
        return cls(icae, train_mode, reader_lora_r, reader_lora_alpha)

    def forward(
        self, input_ids, document_lengths, prompt_answer_ids, labels, doc_group_ids,
        distractor_key_mask, log_alpha, vds_mask_mode="cross_doc",
    ):
        icae = self.icae
        raw_slots = self.encode_segments(input_ids, document_lengths)
        embeddings = icae.tokens_to_embeddings(prompt_answer_ids)
        embeddings[prompt_answer_ids == icae.vocab_size] = raw_slots.flatten(0, 1).to(embeddings)
        reader_mask = prompt_answer_ids.ne(icae.pad_token_id)
        position_ids = reader_mask.long().cumsum(dim=1).sub_(1).clamp_min_(0)
        vds_mask = build_vds_attention_mask(
            reader_mask, doc_group_ids, distractor_key_mask, log_alpha,
            mask_mode=vds_mask_mode, dtype=embeddings.dtype,
        )
        with self._use_adapters(["reader"] if self.train_mode == "joint_unfreeze" else []):
            hidden = self._base.model(
                inputs_embeds=embeddings, attention_mask=vds_mask, position_ids=position_ids,
                use_cache=False, return_dict=True,
            ).last_hidden_state
        return {
            "loss": self._answer_loss(hidden, labels, reader_mask),
            "writer_tokens": input_ids.numel() + len(raw_slots) * icae.mem_size,
            "reader_tokens": reader_mask.sum(),
        }
