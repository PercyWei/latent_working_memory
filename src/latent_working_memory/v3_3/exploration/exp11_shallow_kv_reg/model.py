"""训练时从原生 ICAE Reader 的浅层读取可微分的槽位 K/V。"""

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from ..exp5_antibias_projector.model import AdapterICAE
from .regularizer import ShallowKVRegularizer
from .target_stats import kv_modules

TRAIN_MODES = ("encoder_only", "joint_unfreeze")


class ShallowKVRegICAE(AdapterICAE):
    """共享 Writer 和 Reader 基座，沿用仅保存 ICAE 适配器的 checkpoint 格式。"""

    def __init__(
        self,
        icae,
        regularizer: ShallowKVRegularizer,
        train_mode: str = "encoder_only",
        lambda_mean: float = 1.0,
        lambda_top4: float = 1.0,
        reader_lora_r: int = 16,
        reader_lora_alpha: int = 32,
    ):
        if train_mode not in TRAIN_MODES:
            raise ValueError(f"unsupported train_mode: {train_mode}")
        super().__init__(icae, train_mode, reader_lora_r, reader_lora_alpha)
        decoder = self._base.model
        config = decoder.config
        last = max(regularizer.reg_layers)
        kv_shape = (config.num_key_value_heads, decoder.layers[0].self_attn.head_dim)
        if (
            regularizer.model_type != config.model_type
            or last >= len(decoder.layers)
            or regularizer.k_mean_target.shape[1:] != kv_shape
        ):
            raise ValueError("target_stats model_type, layer range or KV shape differs from ICAE")
        self.regularizer = regularizer.to(icae.memory_token_embed.weight.device)
        self.lambda_mean = lambda_mean
        self.lambda_top4 = lambda_top4

        # AdapterICAE 已设置 checkpoint(use_reentrant=False, context_fn=...)，重算时
        # 恢复对应的 LoRA。Qwen3/Mistral 的 GradientCheckpointingLayer 逐层读此开关。
        decoder.gradient_checkpointing = False
        for index, layer in enumerate(decoder.layers):
            layer.gradient_checkpointing = index > last

        self._capture_soft_mask: tuple[Tensor, Tensor] | None = None
        self._keys: list[Tensor] = []
        self._values: list[Tensor] = []
        for index in regularizer.reg_layers:
            key, value = kv_modules(decoder.layers[index].self_attn)
            key.register_forward_hook(self._capture_key)
            value.register_forward_hook(self._capture_value)
        self.train()

    def _capture_key(self, module, inputs, output: Tensor) -> None:
        if self._capture_soft_mask is not None:
            # k_norm 已分头，Mistral 的 k_proj 和两种模型的 v_proj 均为扁平投影。
            shape = self.regularizer.k_mean_target.shape[1:]
            self._keys.append(output[self._capture_soft_mask].reshape(-1, *shape))

    def _capture_value(self, module, inputs, output: Tensor) -> None:
        if self._capture_soft_mask is not None:
            shape = self.regularizer.v_mean_target.shape[1:]
            self._values.append(output[self._capture_soft_mask].reshape(-1, *shape))

    def _read(self, slots: Tensor, reader_ids: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        """仅在 Reader 前向打开采集，返回后不在模块上持有本批计算图。"""
        embeddings = self.icae.tokens_to_embeddings(reader_ids)
        positions = reader_ids.eq(self.icae.vocab_size).nonzero(as_tuple=True)
        embeddings = embeddings.index_put(positions, slots.flatten(0, 1).to(embeddings))
        adapters = ["reader"] if self.train_mode == "joint_unfreeze" else []
        with self._use_adapters(adapters):
            self._capture_soft_mask = positions
            try:
                hidden = self._hidden(embeddings, reader_ids.ne(self.icae.pad_token_id))
                return hidden, self._keys, self._values
            finally:
                self._capture_soft_mask = None
                self._keys, self._values = [], []

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def warmup_ema(
        self, documents: list[list[int]], batch_size: int, reader_prefix_ids: list[int]
    ) -> None:
        """按训练时的系统前缀和分段方式预热，因果注意力下无需问题和答案后缀。"""
        icae = self.icae
        device = icae.memory_token_embed.weight.device

        def batches():
            for start in range(0, len(documents), batch_size):
                docs = documents[start : start + batch_size]
                tokens = torch.tensor([t for doc in docs for t in doc], device=device)
                lengths = list(map(len, docs))
                slots = self.encode_segments(tokens, lengths)
                rows = []
                for length in lengths:
                    count = icae.compute_num_segments(length) * icae.mem_size
                    row = reader_prefix_ids + [icae.vocab_size] * count
                    rows.append(torch.tensor(row, device=device))
                ids = pad_sequence(rows, batch_first=True, padding_value=icae.pad_token_id)
                _, keys, values = self._read(slots, ids)
                yield keys, values

        self.regularizer.init_ema(batches())

    @torch.autocast("cuda", enabled=False)
    def forward(
        self,
        input_ids: Tensor,
        document_lengths: list[int],
        prompt_answer_ids: Tensor,
        labels: Tensor,
        step: int | None = None,
    ) -> dict[str, Tensor | float]:
        """计算答案等权交叉熵和槽位正则，验证时固定训练集 EMA。"""
        slots = self.encode_segments(input_ids, document_lengths)
        hidden, keys, values = self._read(slots, prompt_answer_ids)
        task = self._answer_loss(hidden, labels, prompt_answer_ids.ne(self.icae.pad_token_id))
        reg = self.regularizer(keys, values, update_ema=self.training, step=step)
        loss = task + self.lambda_mean * reg["kv_mean_loss"] + self.lambda_top4 * reg["k_top4_loss"]
        return {"loss": loss, "task_loss": task, **reg}
