"""
setup.py — 固定环境检查（不修改）。

提供前置条件检查和分组成分股读取。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

REQUIRED_FILES = [
    "data/market.duckdb",
    "data/index_market.duckdb",
    "timesfm_autoresearch/experiment.py",
    "local_timesfm_model/model.safetensors",
]


def check_prerequisites(base_dir: str = ".") -> List[str]:
    """返回所有缺失项列表，空列表表示全部就绪。"""
    base = Path(base_dir)
    missing = []
    for f in REQUIRED_FILES:
        if not (base / f).exists():
            missing.append(f)
    return missing


def get_group_symbols(
    group: str,
    index_duckdb: str = "data/index_market.duckdb",
    min_days: int = 200,
) -> List[str]:
    """
    从 index_market.duckdb 读取分组成分股，过滤数据不足的股票。

    Args:
        group:       分组名称（如 "SW_Battery"）
        index_duckdb: index_market.duckdb 路径
        min_days:    最少需要的交易日数

    Returns:
        符合条件的股票代码列表
    """
    import duckdb

    con = duckdb.connect(index_duckdb, read_only=True)
    try:
        # index_constituents: columns = index_symbol, code, name, ...
        symbols_df = con.execute(
            "SELECT DISTINCT code FROM index_constituents WHERE index_symbol = ?",
            [group],
        ).fetchdf()

        if symbols_df.empty:
            return []

        symbols = symbols_df["code"].tolist()

        # 过滤数据不足的股票（从 market.duckdb 的 daily_data 表检查）
        # index_constituents.code 是裸代码（如 002625），daily_data.symbol 是带前缀（如 sz002625）
        from timesfm_cn_forecast.providers import normalize_symbol
        market_db = str(Path(index_duckdb).parent / "market.duckdb")
        market_con = duckdb.connect(market_db, read_only=True)
        try:
            result = []
            for sym in symbols:
                db_sym = normalize_symbol(sym, "duckdb")
                count_df = market_con.execute(
                    "SELECT COUNT(*) as cnt FROM daily_data WHERE symbol = ?", [db_sym]
                ).fetchdf()
                if not count_df.empty and int(count_df["cnt"].iloc[0]) >= min_days:
                    result.append(db_sym)
            return result
        finally:
            market_con.close()
    finally:
        con.close()
