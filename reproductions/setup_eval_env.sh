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
已有环境的 Python 版本不符时，输入 y 或 yes 确认原地重建；默认保留旧环境并退出。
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
method_dir="$project_root/reproductions/$method"
if [[ $method == cdic && -e "$method_dir/.venv" && ! -L "$method_dir/.venv" ]]; then
  printf '请先移走已有的 %s/.venv 目录，再安装 C-DIC。\n' "$method_dir" >&2
  exit 2
fi

rebuild=false
if [[ -e $environment_dir || -L $environment_dir ]]; then
  if [[ ! -f "$environment_dir/pyvenv.cfg" || ! -x "$environment_dir/bin/python" ]]; then
    printf '无法识别虚拟环境，保留原路径：%s\n' "$environment_dir" >&2
    exit 2
  fi
  current_python="$("$environment_dir/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  if [[ $current_python != "$python_minor" ]]; then
    if [[ -L $environment_dir || ! -O $environment_dir ]]; then
      printf '不能覆盖软链接或其他用户的环境：%s。请另选 --env-root。\n' "$environment_dir" >&2
      exit 2
    fi
    printf '%s 使用 Python %s。用 Python %s 重建并覆盖整个环境？[y/N] ' \
      "$environment_dir" "$current_python" "$python_minor" >&2
    if ! IFS= read -r answer || [[ ! $answer =~ ^[Yy]([Ee][Ss])?$ ]]; then
      printf '已保留旧环境。可通过 --env-root 指定新目录。\n' >&2
      exit 2
    fi
    rebuild=true
  fi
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

# 入口脚本会记录解释器的绝对路径，在最终目录安装，检查通过后再删除旧环境。
restore_environment() {
  if [[ -d "$backup/old" ]]; then
    if [[ -e $environment_dir || -L $environment_dir ]]; then
      mv -- "$environment_dir" "$backup/incomplete"
    fi
    mv -- "$backup/old" "$environment_dir"
    printf '安装未完成，已恢复旧环境：%s\n' "$environment_dir" >&2
    rm -rf -- "$backup/incomplete"
  fi
  rmdir -- "$backup"
}

if [[ $rebuild == true ]]; then
  backup="$(mktemp -d "$environment_dir.backup.XXXXXXXX")"
  trap restore_environment EXIT
  mv -- "$environment_dir" "$backup/old"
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
if [[ $rebuild == true ]]; then
  trap - EXIT
  rm -rf -- "$backup"
fi
printf '环境已安装：%s\n' "$environment_dir"
