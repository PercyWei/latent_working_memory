"""用训练后的 ICAE 投影器生成 LongMemEval 答案并记录逐层诊断。"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.longmemeval.data import load_longmemeval

from .. import (
    add_longmemeval_pool_args,
    checkpoint_name,
    load_question_pool,
    model_name,
    pool_path,
    validate_name,
)
from ..backends import ICAEBackend
from ..build_subset import assemble_sessions
from ..exp4_causal_intervention.basis import prepare_question
from ..exp4_causal_intervention.interventions import PRESETS
from ..exp4_causal_intervention.probe import decode_with_diagnostics
from ..exp4_causal_intervention.run import _recorded_predictions
from ..results import generation_metrics
from . import EXPERIMENT_ARTIFACT_ROOT
from .data import SYSTEM_PROMPTS
from .model import load_icae_adapters
from .projector import load_projector


PHASE_DISTRACTORS = {"d0": 0, "dall": "all"}


class TrainedICAEBackend(ICAEBackend):
    @staticmethod
    def _load_adapter(config, checkpoint, mem_size):
        # GPU 复现环境中的 ICAE 与训练共用同一套 adapter 读写契约。
        native = import_module("reproductions.icae.evaluation.model")
        system_prompt = SYSTEM_PROMPTS[config["system_prompt"]]
        adapter = native.load_adapter(
            Path(config["model_path"]).expanduser(),
            Path(config["checkpoint"]).expanduser(),
            "finetuned",
            config["compression_rate"],
            mem_size,
            system_prompt,
        )
        load_icae_adapters(
            adapter.model,
            checkpoint,
            config["reader_lora_r"],
            config["reader_lora_alpha"],
        )
        adapter.model.eval()
        return adapter

    @contextmanager
    def read_mode(self):
        peft_model = self.model.icae
        if "reader" not in peft_model.peft_config:
            with super().read_mode():
                yield
            return
        peft_model.set_adapter("reader")
        try:
            yield
        finally:
            peft_model.set_adapter("default")


class ProjectedICAEBackend(TrainedICAEBackend):
    """在逐会话编码后投影记忆槽，并按检查点设置 reader adapter。"""

    def __init__(self, adapter, projector):
        super().__init__(adapter)
        if (projector.config.mem_size, projector.config.hidden_size) != (
            self.model.mem_size,
            self.model.dim,
        ):
            raise ValueError("projector slot dimensions differ from the ICAE writer")
        self.projector = projector.eval()

    @classmethod
    def from_checkpoint(cls, config, checkpoint):
        adapter = cls._load_adapter(config, checkpoint, config["projector"]["mem_size"])
        projector = load_projector(checkpoint, device=adapter.device)
        if asdict(projector.config) != config["projector"]:
            raise ValueError(f"{checkpoint}: projector configuration differs from the training run")
        return cls(adapter, projector)

    @staticmethod
    def checkpoint_metadata(config, checkpoint):
        return {"projector": config["projector"], "projector_checkpoint": str(checkpoint)}

    def _encode_session(self, text):
        slots, tokens, length = super()._encode_session(text)
        slots = slots.reshape(-1, self.model.mem_size, self.model.dim)
        # 同一会话的所有段属于同一文档。
        doc_ids = torch.zeros(len(slots), dtype=torch.long, device=slots.device)
        projected, _, _ = self.projector(slots, doc_ids)
        return projected.flatten(0, 1), tokens, length


def _latest_checkpoint(run_dir):
    steps = [
        path
        for path in (run_dir / "checkpoints").glob("step-*")
        if path.is_dir() and path.name.removeprefix("step-").isdigit()
    ]
    if not steps:
        raise FileNotFoundError(f"{run_dir}: no Stage 1 checkpoint")
    return max(steps, key=lambda path: int(path.name.removeprefix("step-")))


def _run_question(backend, oracle, sample, full, entry, condition):
    cache = {}
    baseline_q_hidden = None
    distractors = condition["distractors"]

    def read(level, budget, capture_q=False):
        item, order = assemble_sessions(oracle, full, entry, level, source=condition["source"])
        history, prefix, suffix, regions = prepare_question(
            backend,
            item,
            order,
            set(entry["core"]),
            cache,
            None,
            condition["max_new_tokens"],
        )
        context = history.metadata
        del history
        if not capture_q:
            cache.clear()
        with backend.read_mode():
            result = decode_with_diagnostics(
                backend.decoder,
                prefix,
                suffix,
                regions,
                backend.eos_id,
                budget,
                spec=PRESETS["baseline"],
                fold_basis={},
                vocab_mean_norm=1.0,
                vocab_size=backend.vocab_size,
                chunk_size=condition["chunk_size"],
                baseline_q_hidden=baseline_q_hidden,
                capture_q_hidden=capture_q,
            )
        return result, context, order, regions

    if distractors == "all":
        baseline_q_hidden = read(0, 0, capture_q=True)[0].q_hidden_states
    result, context, order, regions = read(distractors, condition["max_new_tokens"])
    hypothesis = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
    return {
        "question_id": sample.id,
        "hypothesis": hypothesis,
        "reference": sample.answer,
        "session_order": order,
        "context": context,
        "regions": regions,
        **generation_metrics(result.token_ids, result.stop_reason, hypothesis, sample.answer),
        "token_ids": result.token_ids,
        "delta_eos": result.delta_eos,
        "layers": result.layers,
        "l0_metadata": result.l0_metadata,
    }


@torch.inference_mode()
def run(args, backend_type=ProjectedICAEBackend):
    started = perf_counter()
    run_dir = args.run_dir.expanduser().resolve()
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = _latest_checkpoint(run_dir)
    run_name = validate_name(config["run_name"])
    original = checkpoint_name("icae", config["checkpoint"])
    settings = {"checkpoint": original, "pool": args.pool if args.pool is not None else original}
    alignment, answerable_ids, guard_ids, pool = load_question_pool(args.alignment, args.pools_dir, settings)
    settings.update(pool=pool["pool_name"], pool_kind=pool["pool_kind"])
    ids = [*answerable_ids, *guard_ids][: args.max_questions]
    directory = args.output_root.expanduser() / "eval" / run_name / f"{args.phase}_{args.source}"
    condition = {
        **settings,
        "benchmark": "longmemeval",
        "method": "icae",
        "condition_name": run_name,
        "model": model_name(config["model_path"]),
        "train_mode": config["train_mode"],
        "system_prompt": config["system_prompt"],
        "compression": f"cr{config['compression_rate']}",
        "run_dir": str(run_dir),
        **backend_type.checkpoint_metadata(config, checkpoint),
        "phase": args.phase,
        "source": args.source,
        "distractors": PHASE_DISTRACTORS[args.phase],
        "question_ids": ids,
        "alignment": str(args.alignment.expanduser().resolve()),
        "pool_path": str(pool_path(args.pools_dir, settings["pool"]).resolve()),
        "benchmark_data": str(args.benchmark_data.expanduser().resolve()),
        "chunk_size": args.chunk_size,
        "max_new_tokens": args.max_new_tokens,
    }
    print(
        f"LongMemEval | {run_name} | {args.phase}/{args.source} | {len(ids)} 题 | {checkpoint.name}"
    )
    print(f"对齐文件 {condition['alignment']} | 题池 {condition['pool_path']} | 输出 {directory}", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        metadata = directory / "condition.json"
        if metadata.exists():
            if not args.resume:
                raise FileExistsError(f"{directory}: evaluation exists; use --resume")
            if json.loads(metadata.read_text(encoding="utf-8")) != condition:
                raise ValueError(f"{metadata}: evaluation settings differ")
        else:
            if (directory / "records.jsonl").exists() or (directory / "predictions.jsonl").exists():
                raise ValueError(f"{directory}: missing condition.json for existing results")
            write_json(metadata, condition)
        records = directory / "records.jsonl"
        completed = _recorded_predictions(records, set(ids))
        if len(completed) < len(ids):
            oracle, full = (
                {
                    sample.id: sample
                    for sample in load_longmemeval(split, condition["benchmark_data"])
                }
                for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
            )
            samples = full if args.source == "s" else oracle
            backend = backend_type.from_checkpoint(config, checkpoint)
            with records.open("a", encoding="utf-8") as stream:
                for index, qid in enumerate(ids, 1):
                    if qid not in completed:
                        row = _run_question(
                            backend,
                            oracle[qid],
                            samples[qid],
                            full[qid],
                            alignment["questions"][qid],
                            condition,
                        )
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        stream.flush()
                        completed[qid] = row["hypothesis"]
                        print(
                            f"[{index}/{len(ids)}] {qid} | {perf_counter() - started:.1f}s",
                            flush=True,
                        )
        write_jsonl(
            directory / "predictions.jsonl",
            ({"question_id": qid, "hypothesis": completed[qid]} for qid in ids),
        )
    print(f"完成 | {len(ids)} 题 | {perf_counter() - started:.1f}s | {directory}", flush=True)
    return directory


def parse_eval_args(argv, output_root, description):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=PHASE_DISTRACTORS)
    parser.add_argument("--source", choices=("s", "oracle"), default="s")
    add_longmemeval_pool_args(parser)
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument("--output-root", type=Path, default=output_root)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    for name in ("max_questions", "chunk_size", "max_new_tokens"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def main(argv=None):
    return run(parse_eval_args(argv, EXPERIMENT_ARTIFACT_ROOT, __doc__))


if __name__ == "__main__":
    main()
