import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from latent_working_memory.data_preparation.cleaning import clean_hotpotqa, clean_two_wiki
from latent_working_memory.data_preparation.cleaning import __main__ as cleaning_cli
from latent_working_memory.data_preparation.cleaning import hotpotqa, two_wiki


@pytest.fixture
def native_qa():
    return {
        "_id": "river",
        "question": "Which river?",
        "answer": "Nile",
        "context": [["River–Nile", ["尼罗河。"]]],
        "supporting_facts": [["ＲＩＶＥＲ Nile", 0]],
    }


def _write_two_wiki(path, rows, serialize_evidence=True):
    columns = ["context", "supporting_facts"]
    if serialize_evidence:
        columns.append("evidences")
    records = [
        {**row, **{key: json.dumps(row[key]) for key in columns}}
        for row in rows
    ]
    pq.write_table(pa.Table.from_pylist(records), path)


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("serialize_evidence", [False, True])
def test_clean_two_wiki_decodes_columns_and_keeps_all_valid_rows(
    tmp_path, native_qa, serialize_evidence,
):
    source, output = tmp_path / "train.parquet", tmp_path / "processed" / "train.jsonl"
    row = dict(native_qa, evidences=[["River", "name", "Nile"]])
    valid = [dict(row, _id=str(i)) for i in range(30_001)]
    invalid = [
        dict(row, answer=" "),
        dict(row, supporting_facts=[["Absent title", 0]]),
        dict(row, supporting_facts=None),
    ]
    _write_two_wiki(source, [*invalid, *valid], serialize_evidence)

    assert clean_two_wiki(source, output) == {"kept": len(valid), "dropped": len(invalid)}
    assert _read_jsonl(output) == [dict(row, split="train") for row in valid]
    assert "尼罗河。" in output.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="separate output file"):
        clean_two_wiki(source, source)


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_clean_hotpotqa_keeps_all_valid_rows(tmp_path, native_qa, suffix):
    source, output = tmp_path / f"hotpot{suffix}", tmp_path / "processed" / "train.jsonl"
    valid = [dict(native_qa, _id=str(i)) for i in range(30_001)]
    invalid = [
        dict(native_qa, answer=None),
        dict(native_qa, context=[]),
        dict(native_qa, supporting_facts=[["Absent title", 0]]),
        {key: value for key, value in native_qa.items() if key != "supporting_facts"},
    ]
    rows = [*valid[:1], *invalid, *valid[1:]]
    payload = json.dumps(rows) if suffix == ".json" else "\n".join(map(json.dumps, rows))
    source.write_text(payload, encoding="utf-8")

    assert clean_hotpotqa(source, output) == {"kept": len(valid), "dropped": len(invalid)}
    assert _read_jsonl(output) == [dict(row, split="train") for row in valid]
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="separate output file"):
        clean_hotpotqa(source, alias)


def test_cleaning_preserves_output_on_failed_write(tmp_path, native_qa):
    source, output = tmp_path / "hotpot.jsonl", tmp_path / "train.jsonl"
    source.write_text(
        json.dumps(native_qa) + "\n" + json.dumps(dict(native_qa, extra=float("nan"))),
        encoding="utf-8",
    )
    output.write_text("original\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Out of range float values"):
        clean_hotpotqa(source, output)
    assert output.read_text(encoding="utf-8") == "original\n"
    assert set(tmp_path.iterdir()) == {source, output}


@pytest.mark.parametrize(
    ("dataset", "expected"),
    [("all", {"2wiki", "hotpotqa"}), ("2wiki", {"2wiki"}), ("hotpotqa", {"hotpotqa"})],
)
def test_cleaning_cli_selects_datasets(tmp_path, native_qa, dataset, expected):
    wiki_input, wiki_output = tmp_path / "two-wiki.parquet", tmp_path / "two-wiki.jsonl"
    hotpot_input, hotpot_output = tmp_path / "hotpot.json", tmp_path / "hotpot.jsonl"
    _write_two_wiki(wiki_input, [dict(native_qa, evidences=[])])
    hotpot_input.write_text(json.dumps([native_qa]), encoding="utf-8")

    cleaning_cli.main([
        "--dataset", dataset,
        "--two-wiki-input", str(wiki_input), "--two-wiki-output", str(wiki_output),
        "--hotpot-input", str(hotpot_input), "--hotpot-output", str(hotpot_output),
    ])

    outputs = {"2wiki": wiki_output, "hotpotqa": hotpot_output}
    assert {name for name, path in outputs.items() if path.exists()} == expected
    for name in expected:
        row = dict(native_qa, split="train")
        if name == "2wiki":
            row["evidences"] = []
        assert _read_jsonl(outputs[name]) == [row]


def test_cleaning_module_clis_accept_paths(tmp_path, native_qa):
    wiki_input, wiki_output = tmp_path / "two-wiki.parquet", tmp_path / "two-wiki.jsonl"
    hotpot_input, hotpot_output = tmp_path / "hotpot.json", tmp_path / "hotpot.jsonl"
    _write_two_wiki(wiki_input, [dict(native_qa, evidences=[])])
    hotpot_input.write_text(json.dumps([native_qa]), encoding="utf-8")

    for module, source, output in (
        (two_wiki, wiki_input, wiki_output), (hotpotqa, hotpot_input, hotpot_output),
    ):
        assert module.main(["--input", str(source), "--output", str(output)]) == {
            "kept": 1, "dropped": 0,
        }
        assert _read_jsonl(output)[0]["split"] == "train"
