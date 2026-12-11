"""Index QA rows by document and pack ICAE writer and reader inputs."""

import hashlib
import json
import math
import random
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.icae.formatting import icae_input_format

SYSTEM_PROMPTS = {"qa": QA_SYSTEM_PROMPT, "none": None}


class AntiBiasQADataset(Dataset):
    """Sample each question's distinct document list from the current split."""

    def __init__(
        self,
        path: Path,
        tokenizer,
        first_mem_id: int,
        ft_token_id: int,
        mem_size: int = 128,
        compression_rate: int = 4,
        num_distractors: int | tuple[int, int] = 0,
        abstention_prob: float = 0.0,
        system_prompt: str = "qa",
        max_doc_tokens: int = 1024,
        abstention_answer: str = "No information available.",
        seed: int = 42,
    ):
        if min(mem_size, compression_rate, max_doc_tokens) < 1:
            raise ValueError("ICAE dimensions and max_doc_tokens must be positive")
        bounds = (num_distractors,) * 2 if isinstance(num_distractors, int) else num_distractors
        self.min_distractors, self.max_distractors = bounds
        if not 0 <= self.min_distractors <= self.max_distractors:
            raise ValueError("num_distractors must give nonnegative, ordered bounds")
        if not 0.0 <= abstention_prob <= 1.0:
            raise ValueError("abstention_prob must be between 0 and 1")
        if system_prompt not in SYSTEM_PROMPTS:
            raise ValueError("system_prompt must be 'qa' or 'none'")
        if tokenizer.eos_token_id is None:
            raise ValueError("ICAE training requires a tokenizer EOS token")
        self.tokenizer = tokenizer
        self.first_mem_id = first_mem_id
        self.mem_size = mem_size
        self.segment_capacity = mem_size * compression_rate
        self.max_doc_tokens = max_doc_tokens
        self.abstention_prob = abstention_prob
        self.abstention_answer = abstention_answer
        self.seed = seed
        self.epoch = 0
        self.template = icae_input_format(
            tokenizer, "finetuned", ft_token_id, SYSTEM_PROMPTS[system_prompt]
        )

        document_index = {}
        self.documents = []
        self.rows = []
        with Path(path).open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                fields = ("input", "prompt", "answer")
                if not isinstance(row, dict) or any(
                    not isinstance(row.get(key), str) or not row[key].strip() for key in fields
                ):
                    raise ValueError(f"{path}:{line_no}: input, prompt and answer require text")
                document = row["input"]
                if document not in document_index:
                    document_index[document] = len(self.documents)
                    self.documents.append(document)
                self.rows.append((document_index[document], row["prompt"], row["answer"]))
        if not self.rows:
            raise ValueError(f"{path}: no QA rows")
        self._check_document_pool(path)
        self.document_tokens = {}

    @cached_property
    def document_ids(self):
        return [
            int.from_bytes(hashlib.blake2b(doc.encode(), digest_size=8).digest(), "big") >> 1
            for doc in self.documents
        ]

    def _check_document_pool(self, path):
        if len(self.documents) - 1 < self.max_distractors + int(self.abstention_prob > 0):
            raise ValueError(f"{path}: too few distinct documents for the distractor setting")

    def __len__(self):
        return len(self.rows)

    def encode_document(self, index: int) -> list[int]:
        if index not in self.document_tokens:
            tokens = self.tokenizer.encode(
                self.documents[index],
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_doc_tokens,
            )
            if not tokens:
                raise ValueError(f"document {index} produced zero tokens")
            self.document_tokens[index] = tokens
        return self.document_tokens[index]

    def _sample_documents(self, positive, rng):
        count = rng.randint(self.min_distractors, self.max_distractors)
        abstain = rng.random() < self.abstention_prob
        sampled = rng.sample(range(len(self.documents) - 1), count + int(abstain))
        doc_indices = [item + (item >= positive) for item in sampled]
        positive_pos = None if abstain else rng.randrange(count + 1)
        if positive_pos is not None:
            doc_indices.insert(positive_pos, positive)
        return doc_indices, positive_pos

    def __getitem__(self, index):
        positive, prompt, answer = self.rows[index]
        rng = random.Random(self.seed + self.epoch * len(self) + index)
        doc_indices, positive_pos = self._sample_documents(positive, rng)
        if positive_pos is None:
            answer = self.abstention_answer
        documents = [self.encode_document(item) for item in doc_indices]
        num_segments = []
        for tokens in documents:
            # ICAE uses near-equal segments, split at this width.
            count = math.ceil(len(tokens) / self.segment_capacity)
            width = math.ceil(len(tokens) / count)
            num_segments.append(math.ceil(len(tokens) / width))
        reader_prompt = (
            self.template["reader_prefix_ids"]
            + [self.first_mem_id] * (sum(num_segments) * self.mem_size)
            + self.template["question_prefix_ids"]
            + self.tokenizer.encode(prompt, add_special_tokens=False)
            + self.template["answer_prefix_ids"]
        )
        targets = self.tokenizer.encode(answer, add_special_tokens=False)
        targets.append(self.tokenizer.eos_token_id)
        reader_ids = reader_prompt + targets
        return {
            "documents": documents,
            "prompt_answer_ids": reader_ids,
            "labels": [-100] * len(reader_prompt) + targets,
            **self._reader_metadata(doc_indices, positive_pos, num_segments, len(reader_ids)),
        }

    def _reader_metadata(self, doc_indices, positive_pos, num_segments, reader_length):
        segment_doc_ids = []
        for doc, count in zip(doc_indices, num_segments, strict=True):
            segment_doc_ids.extend([self.document_ids[doc]] * count)
        return {"segment_doc_ids": segment_doc_ids}


def pack_qa_examples(examples, padding):
    documents = [doc for example in examples for doc in example["documents"]]
    lengths = [len(doc) for doc in documents]
    batch = {
        "input_ids": torch.tensor([token for doc in documents for token in doc]),
        "document_lengths": lengths,
        "document_tokens": sum(lengths),
    }
    for key, pad in padding:
        rows = [torch.tensor(example[key]) for example in examples]
        batch[key] = pad_sequence(rows, batch_first=True, padding_value=pad)
    return batch


@dataclass
class AntiBiasCollator:
    pad_token_id: int

    def __call__(self, examples):
        batch = pack_qa_examples(
            examples, (("prompt_answer_ids", self.pad_token_id), ("labels", -100))
        )
        batch["segment_doc_ids"] = torch.tensor(
            [doc_id for example in examples for doc_id in example["segment_doc_ids"]]
        )
        return batch
