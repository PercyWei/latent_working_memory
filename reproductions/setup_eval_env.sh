#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/prepare_wheel.sh"
usage() {
  cat <<'EOF'
用法：bash reproductions/setup_eval_env.sh <方法> [--env-root <目录>] [--wheel-dir <目录>]

方法：cdic、icae、autocompressors、sdcc、lclm、latentpress、gmsa、cocom、pisco、sedem、activation_beacon、ssa、lact、in_place_ttt、e2_ttt
--env-root  环境根目录，默认 ~；环境保存在 <env-root>/envs/<环境名>
--wheel-dir 预编译 wheel 目录，默认 ~/wheels

服务器需已安装 Python 3.12。
uv 配置默认读取 ${XDG_CONFIG_HOME:-$HOME/.config}/uv/uv.toml，可用 UV_CONFIG_FILE 指定。
EOF
}
if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi
if [[ $1 == --help || $1 == -h ]]; then
  usage
  exit 0
fi
method="$1"
shift
env_root="$HOME"
wheel_dir="$HOME/wheels"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-root|--wheel-dir)
      if [[ $# -lt 2 || -z $2 || $2 == -* ]]; then
        printf '%s 需要目录参数。\n' "$1" >&2
        exit 2
      fi
      if [[ $1 == --env-root ]]; then
        env_root="$2"
      else
        wheel_dir="$2"
      fi
      shift 2
      ;;
    --help|-h) usage; exit 0 ;;
    *) printf '未知参数：%s\n' "$1" >&2; exit 2 ;;
  esac
done
python_minor=3.12
case "$method" in
  cdic|lact|in_place_ttt|e2_ttt|autocompressors|sdcc|lclm|latentpress|gmsa|cocom|pisco|sedem|activation_beacon|ssa) environment_name="$method" ;;
  icae) environment_name=icae-v2 ;;
  *) printf '未知方法：%s\n' "$method" >&2; exit 2 ;;
esac

uv_config_file="${UV_CONFIG_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/uv/uv.toml}"
if [[ ! -f $uv_config_file ]]; then
  printf 'uv 用户配置不存在：%s；请创建该文件或通过 UV_CONFIG_FILE 指定。\n' "$uv_config_file" >&2
  exit 2
fi

if [[ "$env_root" != /* ]]; then
  env_root="$PWD/$env_root"
fi
environment_dir="$env_root/envs/$environment_name"
export UV_PYTHON_DOWNLOADS=never
if [[ -e $environment_dir ]] && [[ "$("$environment_dir/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" != "$python_minor" ]]; then
  printf '%s 需要 Python %s。请通过 --env-root 指定新目录以保留现有环境。\n' "$environment_dir" "$python_minor" >&2
  exit 2
fi

method_dir="$project_root/reproductions/$method"
if [[ $method == cdic && -e "$method_dir/.venv" && ! -L "$method_dir/.venv" ]]; then
  printf '请先移走已有的 %s/.venv 目录，再安装 C-DIC。\n' "$method_dir" >&2
  exit 2
fi

wheels=()
if [[ $method != cdic || $(uname -s) == Linux ]]; then
  while IFS= read -r wheel_url; do
    wheel_file="$(prepare_wheel "$wheel_dir" "$wheel_url")"
    if [[ $method == cdic ]]; then
      link_project_wheel "$wheel_file" "$project_root"
    else
      printf '使用 wheel：%s\n' "$wheel_file"
      wheels+=("$wheel_file")
    fi
  done < <(sed -n 's/^# Official prebuilt wheel: //p' "$project_root/reproductions/requirements-cuda.txt")
fi

if [[ $method == cdic ]]; then
  UV_PROJECT_ENVIRONMENT="$environment_dir" uv --config-file "$uv_config_file" sync \
    --project "$method_dir" --frozen --python "$python_minor"
else
  if [[ ! -e $environment_dir ]]; then
    uv --config-file "$uv_config_file" venv --python "$python_minor" --seed "$environment_dir"
  fi
  install_args=(-r "$method_dir/requirements-eval.txt" "${wheels[@]}")
  if [[ -z ${UV_FIND_LINKS:-} ]]; then
    install_args+=(--find-links "$wheel_dir")
  fi
  if [[ $method == e2_ttt ]]; then
    install_args+=(-e "$method_dir/source/e2_ttt" -e "$method_dir/source/e2_ttt/lm-evaluation-harness")
  fi
  uv --config-file "$uv_config_file" pip install --python "$environment_dir/bin/python" \
    --only-binary flash-attn "${install_args[@]}"
fi
uv --config-file "$uv_config_file" pip check --python "$environment_dir/bin/python"
if [[ $method == cdic ]]; then
  # 让 uv run --project 使用与安装器相同的外部环境。
  ln -sfn -- "$environment_dir" "$method_dir/.venv"
fi
printf '环境已安装：%s\n' "$environment_dir"
