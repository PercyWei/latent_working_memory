"""将变长 ICAE 正文、Reader 输入和监督标签整理为一个微批。"""

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class ICAECollator:
    pad_token_id: int

    def __call__(self, examples):
        batch = {}
        for key in ("prompt_answer_ids", "labels", "input_ids"):
            rows = [torch.as_tensor(example[key], dtype=torch.long) for example in examples]
            padding = -100 if key == "labels" else self.pad_token_id
            batch[key] = pad_sequence(rows, batch_first=True, padding_value=padding)
        batch["document_lengths"] = [len(example["input_ids"]) for example in examples]
        return batch
