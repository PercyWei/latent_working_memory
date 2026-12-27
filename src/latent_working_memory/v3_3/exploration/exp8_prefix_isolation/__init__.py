"""SDCC 原生前缀的会话间因果隔离实验。"""

from .. import experiment_artifact_root


EXPERIMENT_NAME = "exp8_prefix_isolation"
EXPERIMENT_ARTIFACT_ROOT = experiment_artifact_root(EXPERIMENT_NAME)
CONDITIONS = ("baseline", "block_diag", "di_to_ev_blocked", "di_to_di_blocked", "random_edge_mask")
