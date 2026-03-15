"""
config.py — 基础设施层固定配置（不修改）。

所有数据路径、模型路径等写死在这里，实验层直接 import 使用。
"""

from pathlib import Path

# 项目根目录（pyproject.toml 所在位置）
_ROOT = Path(__file__).resolve().parents[1]

# 数据路径
MARKET_DUCKDB       = str(_ROOT / "data" / "market.duckdb")
INDEX_DUCKDB        = str(_ROOT / "data" / "index_market.duckdb")

# 模型路径
LOCAL_MODEL_DIR     = str(_ROOT / "local_timesfm_model")
