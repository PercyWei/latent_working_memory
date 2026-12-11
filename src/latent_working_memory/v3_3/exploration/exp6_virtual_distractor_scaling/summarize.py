"""汇总 VDS 的 LongMemEval 评分、逐层诊断与 exp4 参照。"""

from ..exp5_antibias_projector.summarize import DEFAULT_EXP4_SUMMARY, summary_cli
from ..exp5_antibias_projector.summarize import summarize as summarize_evaluations
from . import EXPERIMENT_ARTIFACT_ROOT


def summarize(root, exp4_summary=DEFAULT_EXP4_SUMMARY):
    return summarize_evaluations(
        root, exp4_summary, title_suffix="exp6_虚拟干扰缩放",
        extra_layer_metrics=(
            ("L0 干扰有效 logit", "L0", "di_eff_per_token_logit"),
            ("L1 Q 漂移", "L1", "q_drift_cosine_last"),
        ),
    )


def main(argv=None):
    summary_cli(summarize, EXPERIMENT_ARTIFACT_ROOT, __doc__, argv)


if __name__ == "__main__":
    main()
