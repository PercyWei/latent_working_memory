#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../../.."
export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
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

exp1_batch_size() {
    case "$1" in
        musique_dev) echo 22 ;;
        musique-dev-ext) echo 9 ;;
        qasper_test) echo 14 ;;
        locomo) echo 12 ;;
        longbench_qa) echo 3 ;;
    esac
}

exp2_batch_size() {
    case "$1" in
        musique_dev) echo 14 ;;
        musique-dev-ext) echo 9 ;;
        qasper_test) echo 14 ;;
        locomo) echo 12 ;;
        longbench_qa) echo 3 ;;
    esac
}

exp2_base_batch_size() {
    case "$1" in
        musique_dev) echo 16 ;;
        musique-dev-ext) echo 8 ;;
        qasper_test) echo 14 ;;
        locomo) echo 12 ;;
        longbench_qa) echo 8 ;;
    esac
}

run_gpu_step() {
    local experiment=$1 ds=$2 out=$3 bs=$4 base_bs=${5:-}
    local name="${experiment}_$ds" module="${experiment#*_}" log="$probe_root/logs/${experiment}_${ds}.log"
    local attempt=0 max_retries=3 use_resume=$resume start_bytes=0 rc=0 args=()
    while true; do
        args=(--source "$source_root/$ds" --run-dir "$out" --batch-size "$bs")
        if $use_resume; then args+=(--resume); fi
        if [[ $experiment == exp2_reader_replay ]]; then
            args+=(--base-batch-size "$base_bs"
                   --exp1-dir "$probe_root/exp1_r0_topk/$ds" --stage-a-checkpoint "$stage_a_ckpt"
                   --base-model-path "$base_model")
        fi
        start_bytes=0
        if [[ -f $log ]]; then start_bytes=$(wc -c < "$log"); fi
        rc=0
        run_step "$name" "$module" "${args[@]}" || rc=$?
        if (( rc == 0 )); then return 0; fi
        if (( attempt >= max_retries )) || ! tail -c +"$((start_bytes + 1))" "$log" | grep -qE "OutOfMemoryError|CUDA out of memory"; then
            return "$rc"
        fi
        attempt=$((attempt + 1))
        bs=$(( bs > 1 ? (bs + 1) / 2 : 1 ))
        if [[ -n $base_bs ]]; then
            base_bs=$(( base_bs > 1 ? (base_bs + 1) / 2 : 1 ))
        fi
        use_resume=true
        printf '[%s] 检测到 OOM，自动减半批量重试 (%d/%d): batch_size=%s%s\n' \
            "$name" "$attempt" "$max_retries" "$bs" "${base_bs:+ base_batch_size=$base_bs}" >&2
    done
}

judge_args_for() {
    local out=$1 ds=$2 vanilla
    judge=(--run-dir "$out" --concurrency "$concurrency")
    if [[ -n $provider ]]; then judge+=(--judge-provider "$provider"); fi
    vanilla=$vanilla_eval_root/$ds
    if [[ $ds == musique* ]]; then vanilla+=_gen128; fi
    if [[ -d $vanilla ]]; then judge+=(--reuse-judge-from "$vanilla"); fi
    if [[ $ds != longbench_qa && -d $stage_a_eval_root/$ds ]]; then
        judge+=(--reuse-judge-from "$stage_a_eval_root/$ds")
    fi
}

judge_pids=()
for experiment in exp1_r0_topk exp2_reader_replay; do
    for ds in "${datasets[@]}"; do
        out=$probe_root/$experiment/$ds
        if [[ $experiment == exp1_r0_topk ]]; then
            run_gpu_step "$experiment" "$ds" "$out" "$(exp1_batch_size "$ds")"
        else
            run_gpu_step "$experiment" "$ds" "$out" "$(exp2_batch_size "$ds")" "$(exp2_base_batch_size "$ds")"
        fi

        judge_args_for "$out" "$ds"
        if [[ $experiment == exp1_r0_topk ]]; then
            done_file="$probe_root/logs/exp1_r0_topk_${ds}_judge.done"
            rm -f -- "$done_file"
            (
                rc=0
                run_step "${experiment}_${ds}_judge" judge "${judge[@]}" || rc=$?
                echo "$rc" > "$done_file"
                exit "$rc"
            ) &
            judge_pids+=("$!")
        else
            exp1_done="$probe_root/logs/exp1_r0_topk_${ds}_judge.done"
            (
                while [[ ! -f $exp1_done ]]; do
                    sleep 1
                done
                exp1_rc=$(<"$exp1_done")
                if (( exp1_rc != 0 )); then
                    echo "[${experiment}_${ds}_judge] 跳过：exp1 judge 失败 (rc=$exp1_rc)" >&2
                    exit "$exp1_rc"
                fi
                run_step "${experiment}_${ds}_judge" judge "${judge[@]}"
            ) &
            judge_pids+=("$!")
        fi
    done
done

judge_failed=0
for pid in "${judge_pids[@]}"; do
    if ! wait "$pid"; then
        judge_failed=1
    fi
done
if (( judge_failed != 0 )); then
    echo "至少一个异步 Judge 任务失败，请检查 $probe_root/logs/" >&2
    exit 1
fi
run_step summarize summarize --probe-root "$probe_root"
printf '总耗时 %ds · %s/report.json\n' "$SECONDS" "$probe_root"
