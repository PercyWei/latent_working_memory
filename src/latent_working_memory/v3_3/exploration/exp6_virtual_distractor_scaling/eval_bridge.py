"""用 VDS 训练后的 ICAE adapter 和原生 FlashAttention 2 评估 LongMemEval。"""

from ..exp5_antibias_projector.eval_bridge import TrainedICAEBackend, parse_eval_args
from ..exp5_antibias_projector.eval_bridge import run as run_evaluation
from . import EXPERIMENT_ARTIFACT_ROOT


class VDSICAEBackend(TrainedICAEBackend):
    @classmethod
    def from_checkpoint(cls, config, checkpoint):
        required = {"writer_adapter.safetensors"}
        if config["train_mode"] == "joint_unfreeze":
            required.add("reader_adapter.safetensors")
        if {p.name for p in checkpoint.glob("*_adapter.safetensors") if p.is_file()} != required:
            raise ValueError(f"{checkpoint}: expected adapter files {sorted(required)}")
        return cls(cls._load_adapter(config, checkpoint, config["mem_size"]))

    @staticmethod
    def checkpoint_metadata(config, checkpoint):
        return {
            "adapter_checkpoint": str(checkpoint),
            **{key: value for key, value in config.items() if key.startswith("vds_")},
        }


def main(argv=None):
    args = parse_eval_args(argv, EXPERIMENT_ARTIFACT_ROOT, __doc__)
    return run_evaluation(args, VDSICAEBackend)


if __name__ == "__main__":
    main()
