"""用原生整段前向和逐 token 的 FP64 计算核验全层向量分解。"""

import ast
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from benchmarks.longmemeval.data import LongMemEvalInput, Session, Turn
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe import probe
from latent_working_memory.v3_3.exploration.soft_inputs import SoftHistory
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms import collect_vector_decomp as vd
from test_experiment import TinyBackend
from test_probe import tiny_model


DI = "distractor_soft"
PHASE = torch.tensor([-1, -1] + [0, 1, 2, -1] * 4 + [0])


def test_import_without_dashboard_dependencies():
    external = {"dotenv", "streamlit", "matplotlib"}
    local = {"spec", "prepare", "dashboard", "figures"}
    blocked = external | {f"{vd.__package__}.{name}" for name in local}
    code = (
        f"import sys; sys.modules.update(dict.fromkeys({blocked!r})); "
        f"import {vd.__name__}"
    )
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    tree = ast.parse(Path(vd.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [item.name for item in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            for module in modules:
                assert (external | local).isdisjoint(module.split(".")), ast.unparse(node)


def _samples():
    # 槽 2 与普通槽方向相反、模长约 124 倍。槽 3 全为证据，干扰区未曝光。
    axis = torch.randn(32)
    for length in (2, 3, 5):
        prefix = torch.randn(len(PHASE), 32)
        text = prefix.clone()
        prefix[PHASE >= 0] *= 0.2
        prefix[PHASE >= 0] += axis
        prefix[PHASE == 2] -= 125 * axis
        regions = {
            "sink_or_system": [(0, 2)],
            "evidence_soft": [(i, i + 1) for i in range(5, len(prefix), 4)],
            DI: [(i, min(i + 3, len(prefix))) for i in range(2, len(prefix), 4)],
            "question_suffix": [(len(prefix), len(prefix) + length)],
        }
        yield prefix, text, torch.randn(length, 32), regions


def _collect(lm, samples):
    full, text = vd.VectorAccumulator("lclm_window", 4), vd.VectorAccumulator()
    for prefix, control, suffix, regions in samples:
        writes = vd.analyze_single_step(
            lm, prefix, suffix, regions, full, chunk_size=3, phase_by_pos=PHASE,
        )
        vd.analyze_single_step(
            lm, control, suffix, regions, text, chunk_size=3, paired_full=(full, writes),
        )
    return full, text


def _native(lm, x):
    """直接截取 RoPE 之前的 K、V，以及 MLP 写入前后的残差。"""
    data = {"raw": x.double()}

    def capture(key, before=False):
        def hook(_, args, output):
            data[key] = (args[0] if before else output)[0].double()
        return hook

    with ExitStack() as hooks:
        hooks.enter_context(lm.model.layers[0].input_layernorm.register_forward_hook(
            capture("normed")
        ))
        for i, layer in enumerate(lm.model.layers):
            attn = layer.self_attn
            key = attn.k_norm if lm.config.model_type == "qwen3" else attn.k_proj
            hooks.enter_context(key.register_forward_hook(capture((i, "k"))))
            hooks.enter_context(attn.v_proj.register_forward_hook(capture((i, "v"))))
            hooks.enter_context(layer.post_attention_layernorm.register_forward_hook(
                capture((i, "mid"), before=True)
            ))
            hooks.enter_context(layer.register_forward_hook(capture((i, "next"))))
        lm.model(inputs_embeds=x[None], use_cache=False)
    for i in range(len(lm.model.layers)):
        for name in ("k", "v"):
            data[i, name] = data[i, name].view(len(x), 2, 8)
    return data


def _check(row, **expected):
    for key, val in expected.items():
        if isinstance(val, torch.Tensor):
            val = val.tolist()
        assert row[key] == pytest.approx(val, abs=1e-5), key


def _rank(centered):
    energies = torch.linalg.svdvals(centered.movedim(0, -2)).square()
    return torch.special.entr(energies / energies.sum(-1, keepdim=True)).sum(-1).exp()


def _p_global(x):
    return x.mean(0).square().sum() / x.square().sum() * len(x)


def _perp(x, ref):
    axis = F.normalize(ref.mean(0), dim=-1)
    mu = x.mean(0)
    orthogonal = mu - (mu * axis).sum(-1, keepdim=True) * axis
    return orthogonal.norm(dim=-1) / (x - mu).square().sum(-1).mean(0).sqrt()


def _check_region(row, x, ref, region):
    mu, other = x.mean(0), ref.mean(0)
    cos = F.cosine_similarity(mu, other, dim=-1)
    ranks = _rank(x - mu)
    _check(row, tokens=len(x), total_energy=x.square().sum() / len(x),
           mean_energy=mu.square().sum(), centered_energy=(x - mu).square().sum() / len(x),
           p_global=_p_global(x), erank_centered=ranks.mean(), mean_cos_vs_text=cos.mean(),
           mean_shift_energy_vs_text=(mu - other).square().sum(),
           total_mse_vs_text_mean=(x - other).square().sum() / len(x))
    if x.ndim == 2:
        _check(row, mean_norm=x.norm(dim=-1).mean(), r_perp=_perp(x, ref))
        return
    acc = probe._KeyEnergy()
    acc.update(x.transpose(0, 1))
    _check(row, p_global=acc.p_global(), erank_centered=acc.erank_centered(),
           mean_cos_vs_text=probe.mean_cosine(mu, other),
           mean_cos_vs_text_concat=F.cosine_similarity(mu.flatten(), other.flatten(), dim=0),
           r_perp_concat=_perp(x.flatten(1), ref.flatten(1)), r_perp_head_mean=_perp(x, ref).mean())
    if region == DI:
        _check(row, per_head_p_global=[float(_p_global(head)) for head in x.unbind(1)],
               per_head_erank_centered=ranks, per_head_mean_cos_vs_text=cos,
               per_head_r_perp=_perp(x, ref))


def _check_slots(row, x, ref, phases):
    assert (row["phase_kind"], row["phase_period"]) == ("lclm_window", 4)
    mu, other = x.mean(0), ref.mean(0)
    centered = (x - mu).square().sum() / len(x)
    residual = torch.empty_like(x)
    for slot in range(3):
        selected = phases == slot
        mean = x[selected].mean(0)
        residual[selected] = x[selected] - mean
        shift = (mean - mu).square().sum()
        _check({key: val[slot] for key, val in row.items() if key.startswith("per_slot_")},
               per_slot_variance_share=selected.sum() * shift / len(x) / centered,
               per_slot_shift_energy=shift,
               per_slot_within_energy=residual[selected].square().sum() / selected.sum(),
               per_slot_cos_vs_mean=F.cosine_similarity(mean, mu, dim=-1).mean(),
               per_slot_cos_vs_mean_concat=F.cosine_similarity(mean.flatten(), mu.flatten(), dim=0),
               per_slot_cos_vs_text_mean=F.cosine_similarity(mean, other, dim=-1).mean())
    assert all(v[3] is None for k, v in row.items() if k.startswith("per_slot_"))
    counts = torch.bincount(phases, minlength=4)
    within = residual.square().sum() / len(x)
    _check(row, tokens=len(x), counts=counts, exposure=counts.double() / len(x),
           between_energy=centered - within, within_energy=within,
           between_share=sum(row["per_slot_variance_share"][:3]),
           mean_shift_energy_vs_text=(mu - other).square().sum(),
           total_mse_vs_text_mean=(x - other).square().sum() / len(x),
           erank_centered=_rank(x - mu).mean(), erank_within_slot=_rank(residual).mean())
    _check(row, total_mse_vs_text_mean=row["mean_shift_energy_vs_text"] + row["between_energy"]
           + row["within_energy"])
    assert row["erank_within_slot"] > row["erank_centered"] + 1


def _check_mlp(row, full, text):
    stats, writes, controls = [], [], []
    for (x, y), (a, b) in zip(full, text, strict=True):
        m, control = y - x, b - a
        writes.append(m)
        controls.append(control)
        norm = m.norm(dim=-1)
        cos = F.cosine_similarity(m, control, dim=-1)
        cross = 2 * (x * m).sum(-1)
        delta = y.square().sum(-1) - x.square().sum(-1)
        stats.append(dict(
            x_energy=x.square().sum(-1).mean(), m_energy=norm.square().mean(),
            cross_term=cross.mean(), delta_energy=delta.mean(), m_norm_mean=norm.mean(),
            m_norm_max=norm.max(), m_norm_max_to_mean=norm.max() / norm.mean(),
            m_within_q_p_global=_p_global(m), m_last_energy=norm[-1].square(),
            m_last_cross_term=cross[-1], m_last_delta_energy=delta[-1],
            m_all_pos_cos_vs_text_mean=cos.mean(), m_last_pos_cos_vs_text_mean=cos[-1],
        ))
    _check(row, **{k: torch.stack([s[k] for s in stats]).mean() for k in stats[0]})
    _check(row, delta_energy=row["m_energy"] + row["cross_term"],
           m_last_delta_energy=row["m_last_energy"] + row["m_last_cross_term"])
    for name, select in (("m_qmean", lambda m: m.mean(0)), ("m_last", lambda m: m[-1])):
        vectors = torch.stack([select(m) for m in writes])
        other = torch.stack([select(m) for m in controls])
        pairs = torch.combinations(torch.arange(len(vectors)))
        cos = F.cosine_similarity(vectors[pairs[:, 0]], vectors[pairs[:, 1]])
        _check(row, **{
            f"{name}_pair_cos": cos.mean(), f"{name}_p_global": _p_global(vectors),
            f"{name}_erank_centered": _rank(vectors - vectors.mean(0)),
            f"{name}_cos_vs_text": F.cosine_similarity(vectors.mean(0), other.mean(0), dim=0),
        })
    channels = torch.stack([m[-1] for m in writes]).square().mean(0)
    ref_energy = torch.stack([m.square().sum(-1).mean() for m in controls]).mean()
    ref_delta = torch.stack([(b.square() - a.square()).sum(-1).mean() for a, b in text]).mean()
    _check(row, m_last_top10_channel_energy_share=channels.topk(10).values.sum() / channels.sum(),
           m_energy_ratio_vs_text=row["m_energy"] / ref_energy,
           delta_energy_diff_vs_text=row["delta_energy"] - ref_delta)


@pytest.mark.parametrize("kind", ["qwen3", "mistral"])
@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_all_layers_against_native(kind):
    lm = tiny_model(kind)
    for layer in lm.model.layers:
        layer.mlp.down_proj.weight.mul_(10)
    samples = list(_samples())
    full, text = _collect(lm, samples)
    result = full.summary(text)
    refs = [
        (_native(lm, torch.cat([prefix, suffix])), _native(lm, torch.cat([control, suffix])), regions)
        for prefix, control, suffix, regions in samples
    ]

    def check_space(row, name, key):
        for region in REGIONS:
            x, other = [
                torch.cat([pair[j][key][a:b] for pair in refs for a, b in pair[2][region]])
                for j in (0, 1)
            ]
            _check_region(row[name][region], x, other, region)
            if region == DI:
                _check_slots(row[f"{name}_slots"], x, other, PHASE[PHASE >= 0].repeat(len(samples)))

    for name in ("raw", "normed"):
        check_space(result["l0_hidden"], name, name)
    assert [layer["layer"] for layer in result["layers"]] == [0, 1]
    for i, layer in enumerate(result["layers"]):
        for name in ("k", "v"):
            check_space(layer, name, (i, name))
        sides = [
            [(pair[j][i, "mid"][len(PHASE):], pair[j][i, "next"][len(PHASE):]) for pair in refs]
            for j in (0, 1)
        ]
        _check_mlp(layer["ques_mlp"], *sides)


def _assert_summary_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in expected:
            _assert_summary_equal(actual[k], expected[k])
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            _assert_summary_equal(a, b)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-8, rel=1e-9)
    else:
        assert actual == expected


@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_shards_and_cohort_merge():
    lm = tiny_model("mistral")
    samples = list(_samples())
    full, text = _collect(lm, samples)
    a, b = _collect(lm, samples[:2]), _collect(lm, samples[2:])
    merged = []
    groups = {}
    for name, first, second in zip(("full", "text"), a, b, strict=True):
        groups[name] = {"answerable": first, "guard": second}
        acc = vd.VectorAccumulator()
        acc.merge_state_(first.state_dict())
        acc.merge_state_(second.state_dict())
        merged.append(acc)
    combined = vd._summarize(groups, "s", "cpu")
    for name, joint, single in (
        ("full", merged[0].summary(merged[1]), full.summary(text)),
        ("text", merged[1].summary(), text.summary()),
    ):
        by_cohort = combined[f"s_dall_{name}"]
        assert by_cohort["all"] == joint
        assert [by_cohort[k]["questions"] for k in ("all", "answerable", "guard")] == [3, 2, 1]
        # 改变 FP64 求和顺序时仅允许舍入误差，递归核对所有字段。
        _assert_summary_equal(joint, single)
    with pytest.raises(ValueError, match="phase_period"):
        merged[0].merge_state_(text.state_dict())


@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_zero_vectors_and_invalid_slots():
    lm = tiny_model("qwen3")
    prefix, _, suffix, regions = next(_samples())
    prefix.zero_()
    suffix.zero_()
    for invalid in (-1, 4):
        phases = PHASE.clone()
        phases[2] = invalid
        with pytest.raises(ValueError, match="phase"):
            vd.analyze_single_step(lm, prefix, suffix, regions, vd.VectorAccumulator("lclm_window", 4),
                                   phase_by_pos=phases)
    full, text = _collect(lm, [(prefix, prefix, suffix, regions)])
    result = full.summary(text)
    json.dumps(result, allow_nan=False)
    hidden = result["l0_hidden"]["raw"][DI]
    for key in ("p_global", "erank_centered", "r_perp", "mean_cos_vs_text"):
        assert hidden[key] is None
    assert hidden["total_mse_vs_text_mean"] == 0
    for layer in result["layers"]:
        for key in ("k", "v"):
            assert layer[f"{key}_slots"]["between_share"] is None
            for field, value in layer[key][DI].items():
                if field.startswith("per_head_"):
                    assert value == [None, None]
        mlp = layer["ques_mlp"]
        for key in ("m_norm_max_to_mean", "m_within_q_p_global", "m_energy_ratio_vs_text",
                    "m_last_p_global", "m_last_top10_channel_energy_share"):
            assert mlp[key] is None


@pytest.fixture
def make_plan(tmp_path):
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps({"questions": {q: {"core": [0]} for q in "1234"}}))

    def create(name, ratio=None, ids="123", method="sdcc", **changes):
        path = tmp_path / name
        path.mkdir()
        plan = {
            "benchmark": "longmemeval", "method": method, "checkpoint": "tiny", "source": "s",
            "compression": name, "ratio": ratio, "question_ids": list(ids),
            "cohorts": {qid: "guard" if qid == "3" else "answerable" for qid in ids},
            "args": {
                "benchmark_data": str(tmp_path), "alignment": str(alignment), "chunk_size": 3,
                "model_path": "model", "checkpoint": None if method == "full_context" else "weights",
            },
            **changes,
        }
        (path / "plan.json").write_text(json.dumps(plan))
        return str(path)

    return create


@pytest.fixture
def backend(tmp_path, monkeypatch):
    calls = SimpleNamespace(load=[], assemble=[], shared=[], single=[])

    def assembler(data, questions, source):
        assert Path(data) == tmp_path and source == "s"
        calls.assemble.append(list(questions))

        def assemble(qid, d):
            assert d == "all" and qid in questions
            sessions = tuple(Session("today", (Turn("user", text),)) for text in ("core", qid))
            return LongMemEvalInput(sessions, qid, "today"), [0, int(qid)]

        return assemble

    class Backend(TinyBackend):
        special_ids = {0}

        def history(self, idx, ratio):
            n = 4 if ratio is None else 3
            slots = self.decoder.get_input_embeddings()(4 * idx + torch.arange(n))
            meta = {"session_slot_spans": {0: (0, 1), idx: (1, n)}}
            if self.method == "lclm":
                meta.update(mode="compressed", encoder_window_size=8, compression_ratio=2)
            elif self.method == "full_context":
                meta.update(mode="full_context")
            return SoftHistory(slots.double(), {0: (0, 1)}, [], meta)

        def encode_ratios(self, texts, order, core, ratios):
            calls.shared.append((order[1], ratios))
            return [self.history(order[1], ratio) for ratio in ratios]

        def encode(self, texts, order, core, cache, ratio):
            calls.single.append((order[1], ratio))
            return self.history(order[1], ratio)

    model = Backend()

    def load(method, model_path, checkpoint_path, *_):
        calls.load.append((method, model_path, checkpoint_path))
        model.method = method
        model.tokenizer.encode.return_value = [0, 33, 7, 9] if method == "lclm" else [0, 7, 9]
        return model

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(vd, "load_backend", load)
    monkeypatch.setattr(vd, "_session_assembler", assembler)
    return calls


def _read(path):
    raw = path.read_text(encoding="utf-8")
    assert raw.endswith("\n") and raw.count("\n") == 1
    data = json.loads(raw, parse_constant=pytest.fail)
    assert raw == json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    return data


def test_sdcc_shared_encoding_and_overwrite(tmp_path, make_plan, backend):
    first, second = make_plan("dynamic"), make_plan("ratio0.25", 0.25)
    args = [
        "--run-dir", first, "--run-dir", second, "--output-root", str(tmp_path),
        "--max-questions", "1", "--model-path", str(tmp_path / "model"),
        "--checkpoint", str(tmp_path / "weights"), "--benchmark-data", str(tmp_path),
        "--alignment", str(tmp_path / "alignment.json"), "--chunk-size", "2",
    ]
    paths = vd.main(args)
    root = tmp_path / "longmemeval/sdcc/tiny"
    assert paths == [root / name / "vector_decomp.json" for name in ("dynamic_s", "ratio0.25_s")]
    assert backend.load == [("sdcc", str(tmp_path / "model"), str(tmp_path / "weights"))]
    assert backend.assemble == [["1"]]
    assert backend.shared == [(1, [None, 0.25])] and not backend.single
    for path, size in zip(paths, (3, 2), strict=True):
        data = _read(path)
        assert data["question_ids"] == ["1"] and data["chunk_size"] == 2
        assert data["dtype"] == "float32" and data["prefix_attention"] == "eager"
        assert data["autocast"] is False
        assert list(data["conditions"]) == ["s_dall_full", "s_dall_text"]
        full, text = [c["all"] for c in data["conditions"].values()]
        assert full["l0_hidden"]["raw"][DI]["tokens"] == size
        assert full["l0_hidden"]["raw"][DI]["mean_shift_energy_vs_text"] > 0
        assert full["layers"][0]["ques_mlp"]["m_all_pos_cos_vs_text_mean"] is not None
        assert text["layers"][0]["ques_mlp"]["m_all_pos_cos_vs_text_mean"] is None
        assert full["layers"][0]["k_slots"] is text["layers"][0]["v_slots"] is None
    paths[0].unlink()
    with pytest.raises(FileExistsError, match="--overwrite"):
        vd.main(args)
    assert len(backend.load) == 1 and not paths[0].exists()
    assert vd.main([*args, "--overwrite"]) == paths


def test_worker_state_and_target_subsets(tmp_path, monkeypatch, make_plan, backend):
    first, second = make_plan("dynamic"), make_plan("ratio0.5", 0.5, "234")
    args = ["--run-dir", first, second, "--output-root", str(tmp_path)]
    expected = [_read(p) for p in vd.main(args)]
    launched = []

    def launch(command, env):
        # 替换进程边界，在 CPU 按真实 worker 入口读写分片。
        launched.append(env["CUDA_VISIBLE_DEVICES"])
        assert command[3] == vd.__name__
        path = vd.main(command[4:])
        assert path.suffix == ".pt" and path.parent.name == ".shards"
        assert not list(path.parent.glob("*.jsonl"))
        return nullcontext(SimpleNamespace(poll=lambda: 0))

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(vd, "subprocess", SimpleNamespace(Popen=launch))
    paths = vd.main([*args, "--overwrite"])
    assert launched == ["0", "1"]
    assert backend.assemble == [list("1234"), ["1", "3"], ["2", "4"]]
    assert backend.single == [(1, None), (4, 0.5)] * 2
    assert not (paths[0].parent / ".shards").exists()
    assert [_read(p) for p in paths] == expected


@pytest.mark.parametrize("method,compression", [("full_context", "full_context"), ("lclm", "cr2")])
def test_variants_and_phases(tmp_path, make_plan, backend, method, compression):
    run = make_plan(compression, method=method)
    data = _read(vd.main(["--run-dir", run, "--output-root", str(tmp_path)]))
    conditions = data["conditions"]
    full = conditions["s_dall_full"]["all"]
    assert full["questions"] == 3
    if method == "lclm":
        assert full["l0_hidden"]["raw_slots"]["counts"] == [0, 3, 3, 3]
        assert full["layers"][1]["v_slots"]["phase_kind"] == "lclm_window"
        unpaired = conditions["s_dall_text"]["all"]
    else:
        assert list(conditions) == ["s_dall_full"]
        unpaired = full
    for name in ("raw", "normed"):
        assert unpaired["l0_hidden"][f"{name}_slots"] is None
        assert unpaired["l0_hidden"][name][DI]["mean_cos_vs_text"] is None
    for layer in unpaired["layers"]:
        for key in ("k", "v"):
            assert layer[f"{key}_slots"] is None
            for region in REGIONS:
                assert layer[key][region]["mean_shift_energy_vs_text"] is None
                assert layer[key][region]["r_perp_head_mean"] is None
            assert layer[key][DI]["per_head_mean_cos_vs_text"] == [None]
        assert all(v is None for k, v in layer["ques_mlp"].items() if "vs_text" in k)


def test_cli_checks_before_loading(tmp_path, make_plan, backend):
    first = make_plan("dynamic")
    args = ["--output-root", str(tmp_path), "--run-dir", first]
    with pytest.raises(SystemExit):
        vd.main([])
    with pytest.raises(SystemExit):
        vd.main([*args, "--max-questions", "0"])
    with pytest.raises(ValueError, match="chunk-size"):
        vd.main([*args, "--chunk-size", "0"])
    for name, change, message in (
        ("different", {"checkpoint": "other"}, "checkpoint"),
        ("other", {"method": "icae"}, "sdcc"),
        ("missing", {"cohorts": {"1": "answerable"}}, "cohort"),
        ("conflict", {"cohorts": dict.fromkeys("123", "guard")}, "conflicting cohort"),
    ):
        second = make_plan(name, **change)
        with pytest.raises(ValueError, match=message):
            vd.main([*args, second, "--max-questions", "1"])
    assert not backend.load
