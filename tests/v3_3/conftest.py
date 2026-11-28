"""让 pytest 控制台入口优先使用检出仓库中的 benchmarks 包。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
