"""核对每题重放预算，比较补入背景、继续按相关性选块和完整读取。"""

from collections import Counter, defaultdict
import json
from statistics import fmean

from benchmarks.io import write_json
from benchmarks.scoring import score_locomo

from .analyze import LME, LOCOMO, ROOT, holm, paired, read_run
from .budget import choose, summarize


def inspect_run(name):
    path = ROOT / "budget" / name
    base = {r["id"]: r for r in read_run(name)[2]}
    with (path / "details.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    if [r["id"] for r in rows] != list(base):
        raise ValueError(f"unexpected question order for {name}")
    for r in rows:
        ref = base[r["id"]]
        expected = choose(ref, r["rank"])
        if r["reference"] != ref["reference"] or set(expected) != set(r["generation"]):
            raise ValueError(f"unexpected reference or conditions for {r['id']}")
        for key, y in r["generation"].items():
            if y["blocks"] != expected[key]:
                raise ValueError(f"selection mismatch for {r['id']}/{key}")
            if name in LOCOMO:
                f1 = score_locomo(y["prediction"], ref["reference"], int(ref["category"]))
                if abs(f1 - y["f1"]) > 1e-10:
                    raise ValueError(f"incorrect F1 for {r['id']}/{key}")
    if summarize(rows, base, name in LOCOMO) != json.loads((path / "summary.json").read_text()):
        raise ValueError(f"cannot reproduce {name}")
    return base, rows


def main():
    judgments = json.loads((ROOT / "budget/review/labels.json").read_text())
    report, tests = {}, []
    for name in LOCOMO + LME:
        base, rows = inspect_run(name)
        scores = defaultdict(list)
        detail = defaultdict(list)
        blanks = Counter()
        for r in rows:
            qid = r["id"]
            ref = base[qid]
            y = r["generation"] | {"full": ref["generation"]["full"]}
            for k, answer in y.items():
                blank = not answer["prediction"].strip()
                if blank:
                    blanks[k] += 1
                score = answer["f1"] if name in LOCOMO else (judgments[name][qid][k] and not blank)
                scores[k].append(score)
            diff = scores["fine16"][-1] - scores["expanded16"][-1]
            if y["fine16"]["slots"] == y["expanded16"]["slots"]:
                detail["equal_slots"].append(diff)
            if ref["overlap"]:
                added = set(y["fine16"]["blocks"]) - set(y["fine4"]["blocks"])
                more = bool(added & set().union(*ref["overlap"]))
                detail["additional_evidence" if more else "no_additional_evidence"].append(diff)

        report[name] = {
            "blank": dict(blanks),
            "rates": {k: fmean(values) for k, values in scores.items()},
            "fine16-expanded16": {k: {"n": len(v), "delta": fmean(v)} for k, v in detail.items()},
        }
        clusters = [r["doc"] for r in rows]
        for a, b in (
            ("expanded16", "fine4"),
            ("fine16", "expanded16"),
            ("fine16", "fine4"),
            ("fine16", "full"),
        ):
            delta = [x - y for x, y in zip(scores[a], scores[b], strict=True)]
            tests.append({"run": name, "contrast": f"{a}-{b}", **paired(clusters, delta)})
    holm(tests)
    write_json(ROOT / "report/budget_paired.json", {"runs": report, "tests": tests})
    for t in tests:
        print(t["run"], t["contrast"], t["delta"], t["holm"])


if __name__ == "__main__":
    main()
