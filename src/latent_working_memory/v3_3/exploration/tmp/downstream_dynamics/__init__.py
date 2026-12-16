"""下游动力学演化的离线数据与本地看板。"""

from .. import TMP_ARTIFACT_ROOT

TOPIC_ARTIFACT_ROOT = TMP_ARTIFACT_ROOT / "downstream_dynamics"
DEFAULT_EXTRACT_PATH = TOPIC_ARTIFACT_ROOT / "probe_extract.json"
DEFAULT_DASHBOARD_DATA_PATH = TOPIC_ARTIFACT_ROOT / "dashboard_data.json"
DEFAULT_FIGURES_DIR = TOPIC_ARTIFACT_ROOT / "figures"
