"""为 ICAE 的 Reader 序列标注文档组与干扰槽位。"""

from dataclasses import dataclass

import torch

from ..exp5_antibias_projector.data import SYSTEM_PROMPTS as SYSTEM_PROMPTS
from ..exp5_antibias_projector.data import AntiBiasQADataset, pack_qa_examples


class VDSQADataset(AntiBiasQADataset):
    def __init__(
        self, path, tokenizer, first_mem_id, ft_token_id, mem_size=128, compression_rate=4,
        num_distractors=0, abstention_prob=0.0, system_prompt="qa", max_doc_tokens=1024,
        abstention_answer="No information available.", seed=42, vds_d0_prob: float = 0.2,
    ):
        if not 0 <= vds_d0_prob <= 1:
            raise ValueError("vds_d0_prob must be between 0 and 1")
        self.vds_d0_prob = vds_d0_prob
        super().__init__(
            path, tokenizer, first_mem_id, ft_token_id, mem_size, compression_rate,
            num_distractors, abstention_prob, system_prompt, max_doc_tokens, abstention_answer, seed,
        )

    def _check_document_pool(self, path):
        if self.max_distractors == 0 or self.vds_d0_prob < 1:
            super()._check_document_pool(path)

    def _sample_documents(self, positive, rng):
        if self.max_distractors > 0 and rng.random() < self.vds_d0_prob:
            return [positive], 0
        return super()._sample_documents(positive, rng)

    def _reader_metadata(self, doc_indices, positive_pos, num_segments, reader_length):
        groups = [-1] * len(self.template["reader_prefix_ids"])
        distractors = [False] * len(groups)
        for k, segments in enumerate(num_segments):
            slots = segments * self.mem_size
            groups.extend([k] * slots)
            distractors.extend([k != positive_pos] * slots)
        qa_length = reader_length - len(groups)
        return {
            "doc_group_ids": groups + [-2] * qa_length,
            "distractor_key_mask": distractors + [False] * qa_length,
            "has_distractors": len(doc_indices) > int(positive_pos is not None),
        }


@dataclass
class VDSCollator:
    pad_token_id: int

    def __call__(self, examples):
        batch = pack_qa_examples(examples, (
            ("prompt_answer_ids", self.pad_token_id), ("labels", -100),
            ("doc_group_ids", -3), ("distractor_key_mask", False),
        ))
        batch["has_distractors"] = torch.tensor(
            [row["has_distractors"] for row in examples], dtype=torch.bool
        )
        return batch
