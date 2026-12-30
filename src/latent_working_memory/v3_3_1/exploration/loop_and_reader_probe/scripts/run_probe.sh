#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../../.."
export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
export PYTHONDONTWRITEBYTECODE=1

package=latent_working_memory.v3_3_1.exploration.loop_and_reader_probe
root=artifacts/v3-3-1
probe_root=$root/exploration/20261230_loop_and_reader_probe
source_root=$root/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_s-chain_20261228/eval/global_step_1600
stage_a=$root/mean-pool_cr8-r64-bs64-s1500_stage-a_s-chain_20261227
stage_a_ckpt=$stage_a/train/checkpoints/global_step_1500/state.pt
stage_a_eval_root=$stage_a/eval/global_step_1500
base_model=$HOME/models/Qwen3-4B-Instruct-2507
vanilla_eval_root=artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507
datasets=(musique_dev musique-dev-ext qasper_test locomo longbench_qa)
concurrency=32
resume=false
provider=

while (( $# )); do
    case "$1" in
        --probe-root) probe_root=$2 ;;
        --source-root) source_root=$2 ;;
        --stage-a-ckpt) stage_a_ckpt=$2 ;;
        --stage-a-eval-root) stage_a_eval_root=$2 ;;
        --base-model) base_model=$2 ;;
        --vanilla-eval-root) vanilla_eval_root=$2 ;;
        --concurrency) concurrency=$2 ;;
        --judge-provider) provider=$2 ;;
        --resume) resume=true; shift; continue ;;
        --datasets)
            shift
            datasets=()
            while (( $# )) && [[ $1 != --* ]]; do
                IFS=' ,' read -r -a names <<< "$1"
                for name in "${names[@]}"; do
                    case "$name" in
                        musique_dev|musique-dev-ext|qasper_test|locomo|longbench_qa) datasets+=("$name") ;;
                        *) echo "未知数据集 $name" >&2; exit 2 ;;
                    esac
                done
                shift
            done
            (( ${#datasets[@]} )) || { echo "--datasets 至少需要一个数据集" >&2; exit 2; }
            continue ;;
        -h|--help)
            cat <<'HELP'
run_probe.sh [--probe-root DIR] [--datasets NAME ...] [--source-root DIR]
             [--stage-a-ckpt FILE] [--stage-a-eval-root DIR] [--base-model DIR]
             [--vanilla-eval-root DIR] [--concurrency 32] [--judge-provider NAME] [--resume]
默认依次运行 musique_dev musique-dev-ext qasper_test locomo longbench_qa。
HELP
            exit 0 ;;
        *) echo "未知参数 $1" >&2; exit 2 ;;
    esac
    shift 2
done

# 创建日志目录前先确认输出与只读输入隔离。
probe_root=$(uv run --no-sync python - "$probe_root" "$source_root" "$stage_a_ckpt" "$stage_a_eval_root" \
    "$base_model" "$vanilla_eval_root" <<'PY'
from contextlib import redirect_stdout
from pathlib import Path
import sys

root, *inputs = map(Path, sys.argv[1:])
root = root.expanduser().resolve()
with redirect_stdout(sys.stderr):
    from latent_working_memory.v3_3_1.exploration.loop_and_reader_probe._common import protect_output
    protect_output(root, inputs)
print(root)
PY
)
mkdir -p -- "$probe_root/logs"

run_step() {
    local start=$SECONDS name=$1 module=$2 log="$probe_root/logs/$1.log"
    shift 2
    printf '[%s] %s\n' "$name" "$log"
    if [[ $module == summarize ]]; then
        uv run --no-sync python -m "$package.$module" "$@" 2>&1 | tee -a "$log"
    elif ! uv run --no-sync python -u -m "$package.$module" "$@" >>"$log" 2>&1; then
        tail -n 12 "$log" >&2
        return 1
    fi
    printf '[%s] 完成 %ds\n' "$name" "$((SECONDS - start))"
}

for experiment in exp1_r0_topk exp2_reader_replay; do
    for ds in "${datasets[@]}"; do
        out=$probe_root/$experiment/$ds
        args=(--source "$source_root/$ds" --run-dir "$out")
        if $resume; then args+=(--resume); fi
        if [[ $experiment == exp2_reader_replay ]]; then
            args+=(--exp1-dir "$probe_root/exp1_r0_topk/$ds" --stage-a-checkpoint "$stage_a_ckpt"
                   --base-model-path "$base_model")
        fi
        run_step "${experiment}_$ds" "${experiment#*_}" "${args[@]}"

        judge=(--run-dir "$out" --concurrency "$concurrency")
        if [[ -n $provider ]]; then judge+=(--judge-provider "$provider"); fi
        vanilla=$vanilla_eval_root/$ds
        if [[ $ds == musique* ]]; then vanilla+=_gen128; fi
        if [[ -d $vanilla ]]; then judge+=(--reuse-judge-from "$vanilla"); fi
        if [[ $ds != longbench_qa && -d $stage_a_eval_root/$ds ]]; then
            judge+=(--reuse-judge-from "$stage_a_eval_root/$ds")
        fi
        run_step "${experiment}_${ds}_judge" judge "${judge[@]}"
    done
done
run_step summarize summarize --probe-root "$probe_root"
printf '总耗时 %ds · %s/report.json\n' "$SECONDS" "$probe_root"
