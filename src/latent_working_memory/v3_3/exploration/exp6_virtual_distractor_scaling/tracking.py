"""通过 ICAE 的独立 SwanLab worker 实时记录或回放 VDS 指标。"""

from ..exp5_antibias_projector.tracking import (
    DEFAULT_SWANLAB_PROJECT as DEFAULT_SWANLAB_PROJECT,
    SwanLabTracker,
    format_metric_values,
    replay_cli,
)

TRAIN_METRICS = {
    "loss": "train/loss",
    "lr": "train/lr",
    "grad_norm": "train/grad_norm",
    "vds_alpha_max": "vds/alpha_max",
    "vds_log_alpha_mean": "vds/log_alpha_mean",
    "vds_d0_frac": "vds/d0_frac",
    "seconds_per_step": "resources/seconds_per_step",
    "peak_allocated_gib": "resources/peak_allocated_gib",
    "document_tokens": "resources/document_tokens",
}


def build_swanlab_metadata(config, project, group, tags=()):
    return {
        "project": project, "group": group, "job_type": "train",
        "tags": sorted({
            "scope:exploration", "exp:exp6", f"train_mode:{config['train_mode']}",
            f"vds_mask_mode:{config['vds_mask_mode']}", *tags,
        }),
    }


def _metric_names(config):
    dev = {"loss": "dev/loss"}
    if config["vds_alpha_max"] > 1:
        dev["vds_loss"] = "dev/vds_loss"
    return {"train": TRAIN_METRICS, "dev": dev}


def defined_metrics(config):
    return [name for split in _metric_names(config).values() for name in split.values()]


def format_swanlab_values(row, config):
    return format_metric_values(row, _metric_names(config)[row["split"]])


class Exp6SwanLabTracker(SwanLabTracker):
    build_metadata = staticmethod(build_swanlab_metadata)
    defined_metrics = staticmethod(defined_metrics)
    format_values = staticmethod(format_swanlab_values)


replay_run = Exp6SwanLabTracker.replay


def main(argv=None):
    replay_cli(replay_run, __doc__, argv)


if __name__ == "__main__":
    main()
