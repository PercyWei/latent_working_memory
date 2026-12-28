"""行为评测的题目、输入与判分协议，以及 LongMemEval、MuSiQue-Ext 和 SQuAD-Ext 适配。"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Protocol

from benchmarks.judge_pool import load_judgments
from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval
from benchmarks.musique.data import QUESTION_FORMAT, load_musique_with_evidence
from benchmarks.qa_extension import paragraph_text, read_qa_rows
from benchmarks.vendor.musique import score_answer

from .. import diagnostic_variants, load_question_pool, longmemeval_run_dir
from ..build_subset import SINGLE_SESSION_TYPES
from ..runtime import longmemeval_assembler


@dataclass(frozen=True)
class BehaviorItem:
    question_id: str
    cohort: str
    reference: str | int
    data: dict  # 组装输入所需的题目索引，随分片传给各进程。


@dataclass(frozen=True)
class PreparedItem:
    texts: dict[int, str]
    order: tuple[int, ...]
    core: set[int]
    question_prompt: str
    metadata: dict


class BehaviorBenchmark(Protocol):
    """plan_items 返回题目及各倍率共用的设置，conditions 按目录名给出完整条件。

    build_loader 接收运行计划与本进程的 items，按题目和干扰级别组装输入。
    判定按题号返回 judge_correct、semantic_refusal。
    """

    name: str
    default_max_new_tokens: int
    default_data_dir: Path

    def add_arguments(self, parser) -> None: ...
    def plan_items(self, args, settings) -> tuple[list[BehaviorItem], dict]: ...
    def conditions(self, args, settings) -> dict[str, dict]: ...
    def run_directory(self, output_root: Path, args, settings) -> Path: ...
    def build_loader(self, job) -> Callable[[BehaviorItem, int | str], PreparedItem]: ...
    def load_judgments(self, cond_dir: Path, predictions: dict[str, str]) -> dict[str, dict]: ...
    def extra_score(self, item: BehaviorItem, hypothesis: str) -> float | None: ...


class LongMemEvalBenchmark:
    name = "longmemeval"
    default_max_new_tokens = 128
    default_data_dir = Path("data/benchmarks/longmemeval")

    def add_arguments(self, parser):
        nonzero = ["2", "4", "8", "16", "32", "all"]
        parser.add_argument("--source", choices=["s", "oracle"], default="s")
        parser.add_argument("--levels", nargs="+", choices=["0", *nonzero],
                            default=["0", "all"], help="干扰会话数，默认 0 all")
        parser.add_argument("--position", choices=["chronological", "front", "middle", "back"],
                            default="chronological")
        parser.add_argument("--no-text", action="store_true", help="关闭等长干扰文本对照")
        parser.add_argument("--text-levels", nargs="+", choices=nonzero,
                            help="仅在指定非零干扰档位运行等长文本对照")
        parser.add_argument("--with-slice", action="store_true", help="固定倍率 SDCC 附加证据切片对照")
        parser.add_argument("--slice-levels", nargs="+", choices=nonzero,
                            help="固定倍率 SDCC 仅在指定非零干扰档位附加证据切片对照")
        parser.add_argument("--max-questions", type=int, help="仅取前 N 道符合条件的可答题")
        parser.add_argument("--max-guards", type=int, help="仅取前 N 道不可答题，0 表示不取")

    def plan_items(self, args, settings):
        if args.max_questions is not None and args.max_questions < 1:
            raise ValueError("--max-questions must be positive")
        if args.max_guards is not None and args.max_guards < 0:
            raise ValueError("--max-guards must be nonnegative")
        alignment, answerable, guards, pool = load_question_pool(args.alignment, args.pools_dir, settings)
        questions = alignment["questions"]
        guards = guards[:args.max_guards]
        if args.position != "chronological":
            guards = []
            answerable = [
                qid for qid in answerable if "_abs" not in qid
                and questions[qid]["question_type"] in SINGLE_SESSION_TYPES
                and len(questions[qid]["core"]) == 1
            ]
            if not answerable:
                raise ValueError("no questions match this position condition")
        # 对齐阶段已核对 Oracle 与 S 的参考答案相同。规划只读较小的 Oracle。
        answers = {s.id: s.answer for s in load_longmemeval("longmemeval_oracle", args.benchmark_data)}
        items = [
            BehaviorItem(qid, cohort, answers[qid], questions[qid])
            for cohort, ids in (("answerable", answerable[:args.max_questions]), ("guard", guards))
            for qid in ids
        ]
        return items, {"pool": pool["pool_name"], "pool_kind": pool["pool_kind"]}

    def conditions(self, args, settings):
        if len(args.levels) != len(set(args.levels)):
            raise ValueError("--levels must be distinct")
        for flag, selected in (("--text-levels", args.text_levels),
                               ("--slice-levels", args.slice_levels)):
            if selected is not None:
                if len(selected) != len(set(selected)):
                    raise ValueError(f"{flag} must be distinct")
                if not set(selected).issubset(args.levels):
                    raise ValueError(f"{flag} must be a subset of --levels")
        if args.text_levels is not None:
            if args.no_text:
                raise ValueError("--text-levels and --no-text are mutually exclusive")
            if diagnostic_variants(settings, "all") == ("full",):
                raise ValueError("--text-levels requires a compressed history")
        if args.slice_levels is not None and args.with_slice:
            raise ValueError("--slice-levels and --with-slice are mutually exclusive")
        if args.with_slice or args.slice_levels is not None:
            if settings["method"] != "sdcc" or settings["ratio"] is None:
                flag = "--with-slice" if args.with_slice else "--slice-levels"
                raise ValueError(f"{flag} requires --method sdcc with a fixed --ratio or --ratios")
        conditions = {}
        for level in args.levels:
            d = level if level == "all" else int(level)
            variants = diagnostic_variants(settings, d)
            if args.no_text or (args.text_levels is not None and level not in args.text_levels):
                variants = ("full",)
            if d != 0 and (args.with_slice or level in (args.slice_levels or ())):
                variants += ("slice",)
            for variant in variants:
                conditions[f"{args.source}_d{d}_{variant}"] = {
                    **settings, "source": args.source, "position": args.position,
                    "distractors": d, "variant": variant,
                }
        return conditions

    def run_directory(self, output_root, args, settings):
        position = "" if args.position == "chronological" else f"_{args.position}"
        return longmemeval_run_dir(output_root, settings, f"{settings['compression']}{position}_{args.source}")

    def build_loader(self, job):
        args = job["args"]
        questions = {item.question_id: item.data for item in job["items"]}
        assemble = longmemeval_assembler(
            args["benchmark_data"], questions, args["source"], args["position"],
        )

        def load(item, distractors):
            sample, order = assemble(item.question_id, distractors)
            texts = {
                idx: format_history(replace(sample, sessions=(session,)))
                for idx, session in zip(order, sample.sessions, strict=True)
            }
            return PreparedItem(texts, order, set(item.data["core"]), format_question(sample), {
                "question": sample.question, "question_date": sample.question_date,
                "question_type": item.data["question_type"],
            })

        return load

    def load_judgments(self, cond_dir, predictions):
        # 判分依赖安装在汇总用的主环境中，与各方法的 GPU 生成环境分离。
        judge_model = import_module("benchmarks.longmemeval.judge").JUDGE_MODEL
        path = cond_dir / "details.jsonl"
        labels = {}
        for row in load_judgments(path, predictions).values():
            qid = row["question_id"]
            result = row["autoeval_label"]
            if (row["hypothesis"] != predictions[qid] or result["model"] != judge_model
                    or type(result["label"]) is not bool):
                raise ValueError(f"{path}: invalid or mismatched judgment for {qid}")
            refusal = None
            if "refusal_label" in row:
                refusal = row["refusal_label"]["label"]
                if type(refusal) is not bool:
                    raise ValueError(f"{path}: expected a boolean refusal judgment for {qid}")
            labels[qid] = {"judge_correct": result["label"], "semantic_refusal": refusal}
        return labels

    def extra_score(self, item, hypothesis):
        return None


def _musique_metadata(sample):
    return {
        "question_type": f"{sample.hops}hop", "hops": sample.hops,
        "question": sample.question, "references": list(sample.references),
    }


class MuSiQueExtBenchmark:
    name = "musique_ext"
    default_max_new_tokens = 128
    default_data_dir = Path("data/benchmarks/musique")

    def add_arguments(self, parser):
        parser.add_argument("--max-questions", type=int, help="仅取前 N 道题")

    def plan_items(self, args, settings):
        if args.max_questions is not None and args.max_questions < 1:
            raise ValueError("--max-questions must be positive")
        samples = load_musique_with_evidence("dev", args.benchmark_data, input_variant="ext")
        items = [
            BehaviorItem(sample.id, "answerable", sample.references[0], {
                **_musique_metadata(sample), "supporting_spans": [list(s) for s in spans],
            })
            for sample, spans in samples[:args.max_questions]
        ]
        return items, {"pool": "musique-dev-ext", "pool_kind": self.name}

    def conditions(self, args, settings):
        return {}

    def run_directory(self, output_root, args, settings):
        return output_root / self.name / settings.get("compression", "ext")

    def build_loader(self, job):
        args = job["args"]
        pairs = load_musique_with_evidence("dev", args["benchmark_data"], input_variant="ext")
        samples = {sample.id: (sample, spans) for sample, spans in pairs}

        def load(item, distractors):
            sample, spans = samples[item.question_id]
            history = sample.history.rstrip("\n")
            if not spans:
                raise ValueError(f"{sample.id}: empty supporting_spans")
            segments = []
            cursor = 0
            for start, end in spans:
                if not cursor <= start < end <= len(history):
                    raise ValueError(f"{sample.id}: invalid or unordered supporting_spans")
                gap = sample.history[cursor:start].strip("\n")
                if gap:
                    segments.append((gap, False))
                segments.append((sample.history[start:end], True))
                cursor = end
            gap = sample.history[cursor:].strip("\n")
            if gap:
                segments.append((gap, False))
            if "\n\n".join(text for text, _ in segments) != history:
                raise ValueError(f"{sample.id}: expected exactly two newlines between segments")
            texts = {i: text for i, (text, _) in enumerate(segments)}
            order = tuple(range(len(segments)))
            core = {i for i, (_, is_core) in enumerate(segments) if is_core}
            prompt = QUESTION_FORMAT.format(question=sample.question)
            return PreparedItem(texts, order, core, prompt, _musique_metadata(sample))

        return load

    def load_judgments(self, cond_dir, predictions):
        raise NotImplementedError("use benchmarks.judge_score for musique_ext")

    def extra_score(self, item, hypothesis):
        return float(score_answer(hypothesis, item.data["references"])[0])


def _squad_metadata(row):
    return {
        "question": row["question"], "references": [row["answer"], *row["answer_aliases"]],
        "article_title": row["article_title"], "fold": row["fold"],
    }


class SQuADExtBenchmark:
    name = "squad_ext"
    default_max_new_tokens = 128
    default_data_dir = Path("data/v3-3/exploration/squad-ext-100k")

    def add_arguments(self, parser):
        parser.add_argument("--max-questions", type=int, help="仅取前 N 道可答题")
        parser.add_argument("--max-guards", type=int, help="仅取前 N 道不可答题，0 表示不取")
        parser.add_argument("--target-tokens", type=int, help="上下文预算，默认 100000")
        parser.add_argument("--position", choices=["chronological", "front", "middle", "back"],
                            default="chronological")

    def plan_items(self, args, settings):
        remaining = {"answerable": args.max_questions, "guard": args.max_guards}
        if any(n is not None and n < 0 for n in remaining.values()):
            raise ValueError("--max-questions and --max-guards must be nonnegative")
        items = []
        for row in read_qa_rows(Path(args.benchmark_data) / "pool.jsonl"):
            cohort = row["cohort"]
            if remaining[cohort] == 0:
                continue
            if remaining[cohort] is not None:
                remaining[cohort] -= 1
            data = {"question_type": "squad_singlehop", **_squad_metadata(row)}
            if cohort == "guard":
                data.update(removed_answer=row["removed_answer"],
                            removed_aliases=row["removed_aliases"])
            items.append(BehaviorItem(row["id"], cohort, row["answer"], data))
        return items, {"pool": "squad-ext-100k", "pool_kind": self.name}

    def conditions(self, args, settings):
        return {}

    def run_directory(self, output_root, args, settings):
        return output_root / self.name / settings.get("compression", "ext")

    def build_loader(self, job):
        args = job["args"]
        target_tokens = args.get("target_tokens")
        if target_tokens is None:
            target_tokens = 100000
        if target_tokens < 0:
            raise ValueError("--target-tokens must be nonnegative")
        position = args.get("position", "chronological")
        pos_map = {"front": 0.0, "middle": 0.5, "back": 1.0}
        rows = {row["id"]: row for row in read_qa_rows(Path(args["benchmark_data"]) / "pool.jsonl")}

        def load(item, distractors):
            row = rows[item.question_id]
            gold = row["gold_paragraph"]
            used = gold["tokens"] if row["cohort"] == "answerable" else 0
            selected = []
            if distractors == 0 or target_tokens == 0:
                if row["cohort"] == "guard":
                    raise ValueError(f"{item.question_id}: guard requires distractors")
            else:
                # 非零预算至少取首段。遇到首个超预算段就停止，保证各档严格按前缀嵌套。
                for p in row["distractor_paragraphs"]:
                    if selected and used + p["tokens"] > target_tokens:
                        break
                    selected.append(p)
                    used += p["tokens"]

            rendered = [paragraph_text(p).removesuffix("\n\n") for p in selected]
            if row["cohort"] == "answerable":
                depth = row["evidence_depth"] if position == "chronological" else pos_map[position]
                insert_at = round(depth * len(selected))
                segments = []
                if insert_at:
                    segments.append("\n\n".join(rendered[:insert_at]))
                core = {len(segments)}
                gold_text = paragraph_text(gold).removesuffix("\n\n")
                segments.append(gold_text)
                if insert_at < len(selected):
                    segments.append("\n\n".join(rendered[insert_at:]))
                rendered.insert(insert_at, gold_text)
                if "\n\n".join(segments) != "\n\n".join(rendered):
                    raise ValueError(f"{item.question_id}: evidence segmentation changed the history")
            else:
                segments = ["\n\n".join(rendered)]
                core = set()
            texts = dict(enumerate(segments))
            prompt = f"\n\nQuestion: {row['question']}"
            return PreparedItem(texts, tuple(texts), core, prompt, {
                **_squad_metadata(row), "cohort": row["cohort"], "target_tokens": target_tokens,
                "selected_distractors": len(selected), "approx_tokens": used,
            })

        return load

    def load_judgments(self, cond_dir, predictions):
        raise NotImplementedError("squad_ext uses reference-based scoring")

    def extra_score(self, item, hypothesis):
        return float(score_answer(hypothesis, item.data["references"])[0])


BENCHMARKS: dict[str, BehaviorBenchmark] = {
    LongMemEvalBenchmark.name: LongMemEvalBenchmark(),
    MuSiQueExtBenchmark.name: MuSiQueExtBenchmark(),
    SQuADExtBenchmark.name: SQuADExtBenchmark(),
}


def get_benchmark(name: str) -> BehaviorBenchmark:
    if name not in BENCHMARKS:
        raise ValueError(f"unknown behavior benchmark: {name}")
    return BENCHMARKS[name]
