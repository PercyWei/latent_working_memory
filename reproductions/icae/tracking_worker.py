"""在仓库根环境中运行 SwanLab SDK，通过标准输入接收主训练进程的增量记录。"""

import json
import os
import sys
from pathlib import Path

import swanlab

from latent_working_memory.tracking_credentials import swanlab_api_key


def main(replies):
    options = json.loads(sys.stdin.readline())
    config = options["config"]
    directory = Path(config["output_dir"])
    mode = options["mode"]
    run = swanlab.init(
        **options["metadata"],
        name=directory.name,
        config=config,
        mode=mode,
        public=False,
        log_dir=str(directory / "swanlab"),
        id=options["id"],
        resume=options["resume"],
        settings=swanlab.Settings(
            api_key=swanlab_api_key() if mode == "online" else None,
            interactive=False,
            terminal={"proxy_type": "none"},
            probe={
                "git": False,
                "hardware": False,
                "monitor": False,
                "requirements": False,
                "runtime": False,
            },
        ),
    )
    try:
        if run.mode != mode:
            raise RuntimeError(f"SwanLab requested {mode}, initialized {run.mode}")
        identity = {"id": run.id, "mode": run.mode, "url": run.url if mode == "online" else None}
        print(json.dumps(identity), file=replies, flush=True)
        for line in sys.stdin:
            message = json.loads(line)
            if "finish" in message:
                break
            if "define" in message:
                for name in message["define"]:
                    run.define_metric(name, x_axis="_step", section_name=name.split("/", 1)[0])
            elif message["values"]:
                run.log(message["values"], step=message["step"])
            print("null", file=replies, flush=True)
        else:
            raise EOFError("ICAE training exited without closing the SwanLab run")
    except BaseException as error:
        run.finish(state="crashed", error=str(error))
        raise
    run.finish(state=message["finish"], error=message.get("error"))
    print("null", file=replies, flush=True)


if __name__ == "__main__":
    # 为协议保留单独的输出流，SDK 的终端消息直接写入训练日志。
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        main(replies)
