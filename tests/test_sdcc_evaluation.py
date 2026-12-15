"""用本地微型 tokenizer 和 CPU 张量核对 SDCC 的评估配置与前缀构造。"""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import comparison_runs
from reproductions.sdcc.evaluation import locomo_adapter, model
from reproductions.sdcc.evaluation.locomo_adapter import SDCCLoCoMo, sdcc_input_format


@pytest.fixture
def tokenizer():
    vocab = ["<eos>", "a", "b", "c", "d", "e", "user", "Context:", "<mem>", "answer"]
    raw = Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocab)}))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, eos_token="<eos>",
        chat_template="user {{ messages[-1].content }} answer",
    )


@pytest.fixture
def cli(tmp_path, tokenizer):
    base, checkpoint = tmp_path / "base", tmp_path / "sdcc"
    tokenizer.save_pretrained(base)
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({
        "base_encoder_model_path": "base", "base_decoder_model_path": "base",
        "feature_extract_method": "mean_pooling", "comp_ratio_or_len": [0.25, 0.125],
        "discretize_ratio_mode": "round", "placeholder_token_id": 8,
    }))
    (checkpoint / "projector.pth").touch()
    for component in ("encoder", "decoder"):
        (checkpoint / component).mkdir()
        (checkpoint / component / "adapter_config.json").write_text("{}")
    parser = argparse.ArgumentParser()
    model.add_arguments(parser)
    return parser, ["--model-path", str(base), "--checkpoint", str(checkpoint)]


@pytest.mark.parametrize("options,ratio,scale,chunk_size", [
    ([], None, 0, 4096),
    (["--compress-ratio-scale", "1"], None, 1, 4096),
    (["--ratio", "0.25", "--prefill-chunk-size", "7"], 0.25, 0, 7),
    (["--ratio", "1", "--compress-ratio-scale", "0"], 1, 0, 4096),
])
def test_configuration(cli, options, ratio, scale, chunk_size):
    parser, required = cli
    settings = model.configuration(parser, parser.parse_args(required + options))
    assert settings["ratio"] == ratio
    assert settings["compress_ratio_scale"] == scale
    assert settings["prefill_chunk_size"] == chunk_size


@pytest.mark.parametrize("options", [
    ["--ratio", "0.25", "--compress-ratio-scale", "-1"],
    *[["--ratio", value] for value in ("0", "-0.1", "1.1", "nan", "inf")],
    *[["--prefill-chunk-size", value] for value in ("0", "-1", "1.5")],
])
def test_invalid_configuration(cli, options, capsys):
    parser, required = cli
    with pytest.raises(SystemExit) as exc:
        model.configuration(parser, parser.parse_args(required + options))
    assert exc.value.code == 2
    assert options[0] in capsys.readouterr().err.splitlines()[-1]


def test_output_names_and_comparison_order():
    cases = [
        ({"compress_ratio_scale": 0.0}, (0, 0), "scale0"),
        ({"compress_ratio_scale": 1.0, "ratio": None}, (0, 1), "scale1"),
        ({"ratio": 0.25}, (1, 4, -0.25), "ratio0.25"),
        ({"ratio": 0.125}, (1, 8, -0.125), "ratio0.125"),
        ({"ratio": 0.0625}, (1, 16, -0.0625), "ratio0.0625"),
    ]
    runs = []
    for options, key, name in reversed(cases):
        settings = {"checkpoint": "/models/sdcc", "compress_ratio_scale": 0.0, **options}
        summary = {"benchmark": "locomo", "method": "sdcc", "settings": settings}
        assert model.setting_output_name(settings) == name
        assert comparison_runs.run_identity(summary) == ("/models/sdcc", "sdcc", key, name)
        runs.append({"summary": summary, "directory": name, "label": name})
    configs = comparison_runs.config_entries(comparison_runs.prepare_runs(runs))
    comparison_runs.assign_compact_labels(configs)
    assert [cfg["label"] for cfg in configs] == [f"sdcc · {name}" for _, _, name in cases]
    assert model.setting_output_name({"compress_ratio_scale": -0.0}) == "scale0"


@pytest.fixture
def bridge():
    bridge = Mock(placeholder_token_id=8, comp_ratio_or_len=(0.25, 0.125),
                  discretize_ratio_mode="round", discretize_compare_in_log=True)
    bridge.encoder.config.max_position_embeddings = 32
    decoder = bridge.decoder
    decoder.get_base_model.return_value = decoder
    decoder.device = torch.device("cpu")
    decoder.config.max_position_embeddings = 16
    decoder.get_input_embeddings.return_value = lambda ids: ids.float().unsqueeze(-1)
    decoder.base_model.side_effect = lambda inputs_embeds, **kwargs: SimpleNamespace(
        past_key_values=((inputs_embeds,),),
    )
    # 两篇正文分别有 2、1 个有效槽，第二篇的预测为 8×，与指定的 4× 不同。
    bridge.get_context_features.return_value = (
        torch.tensor([[[1.], [2.]], [[0.], [3.]]]),
        torch.tensor([[True, True], [False, True]]),
        torch.tensor([[2.], [3.]]),
    )
    bridge.projector.side_effect = lambda features: features + 10
    # 复用上游的实际展开、离散化和动态调用路径，包括五元组返回值。
    for name in ("compute_inputs_embeds", "replace_placeholder_tokens_expand_one",
                 "_discretize_ratio_log"):
        getattr(bridge, name).side_effect = partial(getattr(model.SDCCForEvaluation, name), bridge)
    return bridge


def test_adapter_rejects_fixed_ratio_with_scale(bridge, tokenizer):
    with pytest.raises(ValueError, match="ratio"):
        SDCCLoCoMo(bridge, tokenizer, 1.0, sdcc_input_format(tokenizer, 8), ratio=0.25)


@pytest.mark.parametrize("ratio,scale", [(None, 1.0), (0.25, 0.0)])
def test_encode_histories(bridge, tokenizer, monkeypatch, ratio, scale):
    adapter = SDCCLoCoMo(bridge, tokenizer, scale, sdcc_input_format(tokenizer, 8),
                         ratio=ratio, prefill_chunk_size=2)
    prefill = Mock(wraps=locomo_adapter.prefill_prefixes)
    monkeypatch.setattr(locomo_adapter, "prefill_prefixes", prefill)
    results = adapter.encode_histories(["a b c d e", "a b"])
    if ratio is None:
        bridge.compute_inputs_embeds.assert_called_once()
        assert bridge.compute_inputs_embeds.call_args.kwargs["compress_ratio_scale"] == scale
        bridge._discretize_ratio_log.assert_called_once()
    else:
        bridge.compute_inputs_embeds.assert_not_called()
        bridge._discretize_ratio_log.assert_not_called()
    bridge.get_context_features.assert_called_once()
    inputs = bridge.get_context_features.call_args.kwargs
    assert inputs["comp_ratio_or_len_override"] == ratio
    assert inputs["compress_ratio_scale"] == scale
    assert inputs["context_input_ids"].tolist() == [[1, 2, 3, 4, 5, 0], [0, 0, 0, 1, 2, 0]]
    assert inputs["context_attention_mask"].tolist() == [[1] * 6, [0, 0, 0, 1, 1, 1]]
    bridge.projector.assert_called_once_with(bridge.get_context_features.return_value[0])
    bridge.replace_placeholder_tokens_expand_one.assert_called_once()
    frame = bridge.replace_placeholder_tokens_expand_one.call_args.kwargs
    assert frame["input_ids"].tolist() == [[6, 7, 8]] * 2
    assert frame["attention_mask"].tolist() == [[1, 1, 1]] * 2
    prefill.assert_called_once()
    decoder, prefixes = prefill.call_args.args
    assert decoder is bridge.decoder
    assert prefill.call_args.kwargs == {"chunk_size": 2}
    assert [row.flatten().tolist() for row in prefixes] == [[6, 7, 11, 12], [6, 7, 13]]
    assert [call.kwargs["inputs_embeds"].shape[:2] for call in decoder.base_model.call_args_list] == [
        (2, 2), (2, 1), (1, 1),
    ]
    assert [state[1] for state, _ in results] == [4, 3]
    assert [stats["memory_tokens"] for _, stats in results] == [2, 1]
    assert [stats["retention"] for _, stats in results] == [0.25, 0.125 if ratio is None else 0.25]
    assert [stats["compression_factor"] for _, stats in results] == [4, 8 if ratio is None else 4]


def test_fixed_ratio_prefix_must_leave_room_for_question(bridge, tokenizer):
    bridge.decoder.config.max_position_embeddings = 4
    adapter = SDCCLoCoMo(bridge, tokenizer, 0.0, sdcc_input_format(tokenizer, 8), ratio=0.25)
    with pytest.raises(ValueError, match="prefix fills decoder window"):
        adapter.encode_histories(["a b c d e", "a b"])
    bridge.decoder.base_model.assert_not_called()
