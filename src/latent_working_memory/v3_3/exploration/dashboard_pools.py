"""LongMemEval 看板共用的题池筛选与运行标签。"""

from collections import Counter

from latent_working_memory.dashboard_sidebar import sidebar_view_card

from . import longmemeval_pool_bucket


def select_pool_conditions(conditions, overview):
    buckets = {}
    for key, item in conditions.items():
        c = item["condition"]
        bucket = longmemeval_pool_bucket(c["pool"], c["pool_kind"])
        buckets.setdefault(bucket, {})[key] = item
    if not buckets:
        return conditions
    ordered = sorted(buckets, key=lambda name: (name == "independent", name))
    labels = {
        name: "独立题池" if name == "independent" else f"共同题池 · {name}"
        for name in ordered
    }
    if len(ordered) == 1:
        overview.caption(labels[ordered[0]])
        return conditions
    # “all” 本身也是合法的共同题池名。
    all_pools = "all" if "all" not in labels else "/all"
    labels[all_pools] = "全部题池"
    selected = sidebar_view_card(list(labels), label="题池", format_func=labels.__getitem__)
    return conditions if selected == all_pools else buckets[selected]


def disambiguate_pool_labels(labels, conditions):
    counts = Counter(labels.values())
    qualified = {
        run: label if counts[label] == 1 else f"{label} · {conditions[run]['pool']}"
        for run, label in labels.items()
    }
    counts = Counter(qualified.values())
    return {run: label if counts[label] == 1 else run for run, label in qualified.items()}
