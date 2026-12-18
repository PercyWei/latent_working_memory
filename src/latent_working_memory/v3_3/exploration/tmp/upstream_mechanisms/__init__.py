"""上游表示机理与成因分析的本地数据与看板。"""

from ...exp7_unified_xray_probe import EXPERIMENT_ARTIFACT_ROOT
from ...exp7p_unified_xray_probe import EXPERIMENT_ARTIFACT_ROOT as EXP7P_ARTIFACT_ROOT
from .. import TMP_ARTIFACT_ROOT

TOPIC_ARTIFACT_ROOT = TMP_ARTIFACT_ROOT / "upstream_mechanisms"
DEFAULT_SUMMARY_PATH = EXPERIMENT_ARTIFACT_ROOT / "report/summary.json"
DEFAULT_EXP7P_SUMMARY_PATH = EXP7P_ARTIFACT_ROOT / "report/summary.json"
DEFAULT_L0_HIST_ROOT = TOPIC_ARTIFACT_ROOT / "l0_hist"
DEFAULT_DASHBOARD_DATA_PATH = TOPIC_ARTIFACT_ROOT / "dashboard_data.json"
DEFAULT_FIGURES_DIR = TOPIC_ARTIFACT_ROOT / "figures"
