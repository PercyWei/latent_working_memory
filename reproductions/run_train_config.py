"""从单份复现配置启动一个训练阶段，-- 后的参数原样传给训练器。"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class LaunchPlan:
    config: dict
    command: list[str]
    trainer_argv: list[str]
    env_updates: dict[str, str]


def load_train_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def serialize_args(args, expand_home=True):
    argv = []
    for key, value in args.items():
        if isinstance(value, bool):
            argv.append(f"--{key}" if value else f"--no-{key}")
            continue
        argv.append(f"--{key}")
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not isinstance(item, (str, int, float)):
                raise ValueError(f"--{key} 不支持参数值 {item!r}")
            text = str(item)
            if expand_home and (text == "~" or text.startswith("~/")):
                text = os.path.expanduser(text)
            argv.append(text)
    return argv


def build_launch_plan(config_path, *, ddp_2gpu=False, resume=False, extra_args=(), expand_home=True):
    config = load_train_config(config_path)
    method, stage = config["method"], config["stage"]
    args = config["args"]
    if ddp_2gpu:
        override = config["ddp_2gpu_override"]
        if override is None:
            raise ValueError(f"{method} 不支持 --ddp-2gpu")
        devices = override["cuda_visible_devices"]
        prefix = override["command_prefix"]
        args = args | override["args"]
        injected = prefix[prefix.index("-m") + 2:]
    else:
        devices = config["cuda_visible_devices"]
        prefix = ["bash", config["entrypoint"]]
        # 脚本注入的阶段只计入训练器收到的 argv，不能再传给脚本。
        injected = []
        if method in ("pisco", "ssa"):
            injected = ["--stage", stage]
        elif method in ("sedem", "activation_beacon"):
            injected = [stage]

    if devices not in ("0", "0,1"):
        raise ValueError("cuda_visible_devices 仅允许 0 或 0,1")
    argv = serialize_args(args, expand_home)
    if resume:
        policy = config["resume"]
        if policy is None:
            raise ValueError(f"{method} 不支持 --resume")
        if policy["mode"] == "flag":
            argv.extend(policy["args"])
        elif policy["mode"] != "rerun":
            raise ValueError(f"未知续训方式 {policy['mode']}")
    argv.extend(extra_args)

    pythonpath = [str(PROJECT_ROOT), str(PROJECT_ROOT / "src")]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    env_updates = {
        "CUDA_VISIBLE_DEVICES": devices,
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": os.pathsep.join(pythonpath),
        "PATH": str(Path(config["env"]).expanduser() / "bin") + os.pathsep + os.environ["PATH"],
    }
    if method in ("cocom", "pisco"):
        env_updates["PYTORCH_CUDA_ALLOC_CONF"] = (
            os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "expandable_segments:True"
        )
    return LaunchPlan(config, prefix + argv, injected + argv, env_updates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("config", type=Path, help="训练配置 JSON 路径")
    parser.add_argument("--dry-run", action="store_true", help="只打印启动命令")
    parser.add_argument("--resume", action="store_true", help="从同一输出目录续训")
    parser.add_argument("--ddp-2gpu", action="store_true", help="COCOM / PISCO 双卡 DDP")
    argv = sys.argv[1:] if argv is None else argv
    split = argv.index("--") if "--" in argv else len(argv)
    options = parser.parse_args(argv[:split])
    try:
        plan = build_launch_plan(
            options.config,
            ddp_2gpu=options.ddp_2gpu,
            resume=options.resume,
            extra_args=argv[split + 1:],
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    config = plan.config
    if options.resume and config["resume"]["mode"] == "rerun":
        print("ICAE 使用原命令和输出目录重跑，自动恢复最新断点。", flush=True)
    if options.dry_run:
        # 按训练器的单值参数规则取最后一次指定的输出目录。
        summary = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        summary.add_argument("--output-dir")
        trainer, _ = summary.parse_known_args(plan.trainer_argv)
        print(
            f"method={config['method']} stage={config['stage']} status={config['status']} "
            f"env={config['env']} gpus={plan.env_updates['CUDA_VISIBLE_DEVICES']} "
            f"output_dir={trainer.output_dir}"
        )
        # 保留调用者的搜索路径，避免在可复制的命令中展开整段 PATH。
        assignments = []
        for key, value in plan.env_updates.items():
            if key in ("PATH", "PYTHONPATH") and os.environ.get(key):
                head = value.removesuffix(os.pathsep + os.environ[key])
                assignments.append(f'{key}={shlex.quote(head)}:"${key}"')
            else:
                assignments.append(f"{key}={shlex.quote(value)}")
        print(*assignments, shlex.join(plan.command))
        return 0

    env = os.environ.copy()
    env.update(plan.env_updates)
    subprocess.run(plan.command, cwd=PROJECT_ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
