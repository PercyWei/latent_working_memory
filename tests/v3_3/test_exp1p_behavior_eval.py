"""用 CPU 小模型贯通原生解码、LongMemEval 子集评分、汇总与看板。"""

import ast
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
import torch

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval import judge
from latent_working_memory.v3_3.exploration import probe, score_subset
from latent_working_memory.v3_3.exploration.backends import LCLMBackend
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval import dashboard, run, summarize
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.decode import greedy_decode
from test_lclm_exploration import tiny_adapter
from test_probe import REGION_SPANS, tiny_model
from test_subset import row, write_question_pool


@pytest.mark.parametrize("kind,window", [("qwen3", None), ("mistral", 5)])
@torch.random.fork_rng(devices=[])
def test_native_decode_matches_probe(kind, window):
    lm = tiny_model(kind, window=window)
    x = torch.randn(12, 32)
    prefix, suffix = x[:9], x[9:]

    def compare(eos, reason):
        expected = probe.decode(lm, prefix, suffix, REGION_SPANS, eos, 5, vocab_size=36,
                                gamma=0.0, collect_metrics=False)
        actual = greedy_decode(lm, prefix, suffix, eos, 5, vocab_size=36, chunk_size=4)
        assert actual.token_ids == expected.token_ids
        assert actual.stop_reason == expected.stop_reason == reason
        assert actual.delta_eos == expected.delta_eos
        return actual.token_ids

    tokens = compare(1, "max_new_tokens")
    assert len(tokens) == 5
    assert compare(tokens[0], "eos") == tokens[:1]


IDS = ["z", "a", "a_abs"]
CONDITIONS = ("s_d0_full", "s_dall_full", "s_dall_text")


@pytest.fixture
def generated(tmp_path, monkeypatch):
    kind = "single-session-user"
    core = ("evidence", "2023/04/03", "A detail.")
    noise = ("other", "2023/04/01", "Ω Unrelated detail.")
    for source, sessions in (("oracle", [core]), ("s_cleaned", [noise, core])):
        rows = [dict(row(q, kind, sessions, [] if q.endswith("_abs") else ["evidence"]),
                     question=f"Which detail for {q}?") for q in IDS]
        write_json(tmp_path / f"longmemeval_{source}.json", rows)
    alignment, pools = write_question_pool(
        tmp_path, "tiny", IDS[:2],
        {q: {"core": [1], "distractors": [0], "question_type": kind} for q in IDS}, IDS[2:],
    )
    checkpoint = tmp_path / "tiny"
    checkpoint.mkdir()
    write_json(checkpoint / "model_config.json", {"compression_ratio": 8})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(run, "load_backend", lambda *args: LCLMBackend(tiny_adapter("compressed")))
    root = tmp_path / "exp1p"
    directory = run.main([
        "--method", "lclm", "--checkpoint", str(checkpoint), "--benchmark-data", str(tmp_path),
        "--alignment", str(alignment), "--pools-dir", str(pools), "--output-root", str(root),
        "--max-new-tokens", "4", "--chunk-size", "7",
    ])
    assert directory == root / "longmemeval/lclm/tiny/cr8_s"
    return root, directory


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_generation_judging_and_paired_summary(generated, tmp_path, monkeypatch):
    root, directory = generated
    plan = json.loads((directory / "plan.json").read_text())
    assert plan["question_ids"] == IDS and tuple(plan["conditions"]) == CONDITIONS
    assert not plan["autocast"] and plan["prefix_attention"] == "eager"
    assert json.loads((directory / "done.json").read_text())["records"] == 9
    raw = summarize.summarize(root)
    for name in CONDITIONS:
        path = directory / name
        c = json.loads((path / "condition.json").read_text())
        assert (c["benchmark"], c["source"], c["position"]) == ("longmemeval", "s", "chronological")
        assert c["max_new_tokens"] == 4 and name == f"s_d{c['distractors']}_{c['variant']}"
        records = _rows(path / "records.jsonl")
        assert [r["question_id"] for r in records] == IDS
        assert _rows(path / "predictions.jsonl") == [
            {"question_id": r["question_id"], "hypothesis": r["hypothesis"]} for r in records
        ]
        stats = raw["conditions"][str(path.relative_to(root))]["cohorts"]
        assert {k: v["samples"] for k, v in stats.items()} == {"all": 3, "answerable": 2, "guard": 1}
        assert stats["all"]["judge_accuracy"] is stats["all"]["semantic_refusal_rate"] is None
        abnormal = sum(r["first_eos"] or r["budget_repetition"] for r in records)
        assert stats["all"]["abnormal_rate"] == abnormal / 3
        for r in records:
            assert sum(r["region_tokens"].values()) == r["reader_tokens"]
            assert r["session_order"] == ([1] if c["distractors"] == 0 else [0, 1])
            context = r["context"]
            expected = (r["region_tokens"]["evidence_soft"] if c["variant"] == "text"
                        else context["history_tokens"])
            assert context["soft_tokens"] == expected
            assert not r["actual_exceeds_window"] and not r["budget_exceeds_window"]
            assert "layers" not in r and "hidden_state" not in r
    text_delta = next(p for p in raw["paired"] if p["contrast"] == "full_minus_text")
    for stats in text_delta["cohorts"].values():
        assert stats["reader_tokens"] == 0 and stats["soft_tokens"] > 0
        assert stats["judge_accuracy"] is None

    # 只替换网络请求，实际走官方提示词、拒答规则及 score_subset 的文件读写。
    def completion(model, messages, **kwargs):
        assert model == judge.JUDGE_MODEL
        yes = any(f"Which detail for {q}?" in messages[0]["content"] for q in correct)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "yes" if yes else "no"}}]}

    monkeypatch.setattr(judge, "chat_completion", completion)
    monkeypatch.setattr(score_subset, "chat_completion", completion)
    for name, correct in zip(CONDITIONS, (IDS, ["z"], ["z", "a_abs"]), strict=True):
        path = directory / name
        score_subset.score_subset(path / "predictions.jsonl", tmp_path, concurrency=1)
        assert json.loads((path / "scoring_config.json").read_text())["split"] == "longmemeval_s_cleaned"

    result = summarize.summarize(root)
    assert json.loads((root / "report/summary.json").read_text()) == result
    assert "同题差值" in (root / "report/report.md").read_text()
    full = result["conditions"][str((directory / "s_dall_full").relative_to(root))]["cohorts"]
    assert [full[k]["judge_accuracy"] for k in ("all", "answerable", "guard")] == [1 / 3, 0.5, 0]
    assert full["all"]["semantic_refusal_rate"] == 0
    pairs = {p["contrast"]: p["cohorts"] for p in result["paired"]}
    assert pairs["dall_minus_d0"]["all"]["judge_accuracy"] == -2 / 3
    assert pairs["dall_minus_d0"]["answerable"]["judge_accuracy"] == -0.5
    assert pairs["full_minus_text"]["guard"]["semantic_refusal_rate"] == -1
    assert pairs["full_minus_text"]["all"]["judge_accuracy"] == -1 / 3

    details = directory / "s_dall_text/details.jsonl"
    partial = _rows(details)[1:]
    del partial[0]["refusal_label"]
    write_jsonl(details, partial)
    pair = next(p for p in summarize.collect(root)["paired"] if p["contrast"] == "full_minus_text")
    assert pair["cohorts"]["all"]["judge_accuracy"] == -0.5
    assert pair["cohorts"]["all"]["semantic_refusal_rate"] == -1
    first = partial[0]
    for invalid in ({"hypothesis": first["hypothesis"] + " changed"},
                    {"autoeval_label": {"model": "wrong", "label": True}},
                    {"autoeval_label": {"model": judge.JUDGE_MODEL, "label": 1}}):
        write_jsonl(details, [{**first, **invalid}])
        with pytest.raises(ValueError, match="mismatched"):
            summarize.collect(root)


def test_dashboard_has_no_magic_expressions():
    tree = ast.parse(Path(dashboard.__file__).read_text())
    docs = {n.body[0] for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and ast.get_docstring(n) is not None}
    assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Expr) and n not in docs
                and not isinstance(n.value, (ast.Call, ast.Yield, ast.YieldFrom))]


def test_dashboard_views(generated):
    root, directory = generated
    app = AppTest.from_string(
        f"from {dashboard.__name__} import main\nmain(['--input-root', {str(root)!r}])"
    ).run()

    def sections(*expected):
        assert not app.exception
        cards = [e for e in app.main.children.values()
                 if e.type == "flex_container" and e.proto.flex_container.border]
        assert [card.subheader[0].value for card in cards] == list(expected)
        for chart in app.main.get("vega_lite_chart"):
            spec = json.loads(chart.proto.spec)
            assert spec["description"] and spec["config"]["view"]["stroke"] is None

    sections("条件汇总", "退化对比", "同题配对差值")
    assert len(app.main.dataframe) == 2 and app.main.get("vega_lite_chart")
    app.sidebar.radio[0].set_value("干扰梯度曲线").run()
    sections("生成行为", "评分与拒答", "长度与超窗")
    assert len(app.main.get("vega_lite_chart")) >= 3
    app.sidebar.radio[1].set_value("guard").run()
    app.sidebar.radio[0].set_value("逐题回答对照").run()
    sections("题目与参考答案", "回答对照")
    assert app.main.selectbox[0].options == ["a_abs"]
    assert [c.value for c in app.main.code] == [
        _rows(directory / name / "predictions.jsonl")[-1]["hypothesis"] or "〈空回答〉"
        for name in CONDITIONS
    ]
