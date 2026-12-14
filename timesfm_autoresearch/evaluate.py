"""
evaluate.py — 固定评估器（不修改）。

职责：
  1. 从 DuckDB 加载数据（写死数据源，experiment.py 不关心数据）
  2. 调用 experiment.run_experiment，处理超时
  3. 计算 ROI_Score，返回 StockResult
"""

from __future__ import annotations

import importlib
import inspect
import json
import signal
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

from timesfm_cn_forecast.config import MARKET_DUCKDB
from timesfm_cn_forecast.providers import DataRequest, load_historical_data
from timesfm_cn_forecast.score import calculate_roi_score, calculate_group_score
from timesfm_autoresearch.experiment import ExperimentResult, run_experiment


@dataclass
class StockResult:
    symbol: str
    group: str
    roi_score: float
    roi: float
    win_rate: float
    horizon: int
    avg_return: float
    rmse: float
    status: str         # "keep" | "eval_failed" | "timeout" | "no_data"
    description: str


@dataclass
class GroupResult:
    """组级别聚合结果，主要优化目标。"""
    group: str
    mean_roi_score: float   # 组内平均 ROI_Score（主指标）
    median_roi_score: float
    std_roi_score: float
    min_roi_score: float
    max_roi_score: float
    n_stocks: int           # 有效股票数
    n_total: int            # 总评估股票数
    stock_results: List["StockResult"]


# ---------------------------------------------------------------------------
# 配置快照（自动，不需要 Agent 手动调用）
# ---------------------------------------------------------------------------

_CONFIG_KEYS = ["FEATURE_SET", "CONTEXT_LEN", "TRAIN_DAYS", "HORIZON", "TEST_DAYS", "TRAIN_SOURCE"]
_CONFIG_HEADER = "timestamp\tround_num\tgroup\tconfig_json\tnotes\n"
_round_counter: dict = {}  # group -> count，用于生成轮次编号


def _snapshot_config(log_path: Path, group: str, notes: str = "") -> None:
    """
    自动从 experiment 模块读取当前超参数，追加到 configs.tsv。
    每次 evaluate_group 调用时触发，无需 Agent 手动记录。
    """
    import timesfm_autoresearch.experiment as exp_mod
    importlib.reload(exp_mod)  # 确保读到最新值（Agent 可能刚改过文件）

    config = {k: getattr(exp_mod, k, None) for k in _CONFIG_KEYS}

    # 尝试从源码提取 model 描述（Ridge/Lasso/etc.）
    try:
        src = inspect.getsource(exp_mod.train_linear_adapter)
        for line in src.splitlines():
            line = line.strip()
            if "Ridge" in line or "Lasso" in line or "ElasticNet" in line or "lstsq" in line:
                config["model"] = line[:120]
                break
    except Exception:
        pass

    config_path = log_path.parent / "configs.tsv"
    if not config_path.exists():
        config_path.write_text(_CONFIG_HEADER, encoding="utf-8")

    _round_counter[group] = _round_counter.get(group, 0) + 1
    round_num = _round_counter[group]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    notes_clean = notes.replace("\t", " ").replace("\n", " ")
    line = f"{ts}\t{round_num}\t{group}\t{json.dumps(config, ensure_ascii=False)}\t{notes_clean}\n"
    with open(config_path, "a", encoding="utf-8") as f:
        f.write(line)


# ---------------------------------------------------------------------------
# 数据加载（内部，固定）
# ---------------------------------------------------------------------------

def _load_stock(symbol: str) -> Optional[pd.DataFrame]:
    """从 DuckDB 加载单只股票数据，失败返回 None。"""
    try:
        req = DataRequest(
            provider="duckdb",
            symbol=symbol,
            duckdb_path=MARKET_DUCKDB,
            kline=True,
            value_column="close",
        )
        df = load_historical_data(req)
        if df.empty:
            return None
        df.attrs["symbol"] = symbol
        return df
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 单只股票评估
# ---------------------------------------------------------------------------

def evaluate_stock(
    symbol: str,
    group: str,
    task_dir: Path,
    group_symbols: Optional[List[str]] = None,
    timeout_seconds: int = 600,
) -> StockResult:
    """
    评估单只股票。

    1. 加载 symbol 的历史数据
    2. 若 group_symbols 不为空，加载分组数据（供 group 训练模式使用）
    3. 调用 experiment.run_experiment，处理超时
    4. 计算 ROI_Score，返回 StockResult
    """
    task_dir.mkdir(parents=True, exist_ok=True)

    # 加载目标股票数据
    df_target = _load_stock(symbol)
    if df_target is None:
        return _make_result(symbol, group, None, "no_data", "load failed")

    # 加载分组数据（仅 group 模式需要）
    group_dfs: Optional[List[pd.DataFrame]] = None
    if group_symbols:
        group_dfs = [df for sym in group_symbols if (df := _load_stock(sym)) is not None]

    # 超时保护
    def _timeout_handler(signum, frame):
        raise TimeoutError(f"timeout after {timeout_seconds}s")

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_seconds)
    try:
        result: ExperimentResult = run_experiment(
            df_target=df_target,
            group=group,
            task_dir=task_dir,
            group_dfs=group_dfs,
        )
    except TimeoutError:
        return _make_result(symbol, group, None, "timeout", "experiment timed out")
    finally:
        signal.alarm(0)

    if result.status != "ok":
        mapped = "no_data" if result.status == "no_data" else "eval_failed"
        return _make_result(symbol, group, None, mapped, result.status)

    roi_score = calculate_roi_score(
        roi=result.roi,
        win_rate=result.win_rate,
        horizon=result.horizon,
        train_source=result.train_source,
        sharpe=result.sharpe,
        max_dd=result.max_dd,
        excess_roi=result.excess_roi,
    )

    return StockResult(
        symbol=symbol, group=group,
        roi_score=roi_score, roi=result.roi,
        win_rate=result.win_rate, horizon=result.horizon,
        avg_return=result.avg_return, rmse=result.rmse,
        status="keep",
        description=f"train_source={result.train_source}",
    )


# ---------------------------------------------------------------------------
# 分组批量评估
# ---------------------------------------------------------------------------

def evaluate_group(
    symbols: List[str],
    group: str,
    base_task_dir: Path,
    group_symbols: Optional[List[str]] = None,
    timeout_seconds: int = 600,
    log_path: str = "results.tsv",
    notes: str = "",
) -> List[StockResult]:
    """对一个 group 内所有股票逐只评估，返回结果列表。
    
    每次调用时自动快照当前 experiment.py 的超参数到 configs.tsv，无需手动记录。
    notes 可选，用于描述本轮改动（如 "尝试 Ridge alpha=0.2"）。
    """
    _snapshot_config(Path(log_path), group, notes=notes)
    results = []
    for sym in symbols:
        task_dir = base_task_dir / group / sym
        r = evaluate_stock(
            symbol=sym,
            group=group,
            task_dir=task_dir,
            group_symbols=group_symbols,
            timeout_seconds=timeout_seconds,
        )
        results.append(r)
    return results


def evaluate_groups(
    groups: List[str],
    base_task_dir: Path,
    sample_size: Optional[int] = None,
    min_days: int = 200,
    timeout_seconds: int = 600,
    log_path: str = "results.tsv",
    notes: str = "",
) -> List[GroupResult]:
    """
    对多个指数分组批量评估，返回 GroupResult 列表（按组平均 ROI_Score 降序）。

    这是主要评估入口。组平均 ROI_Score 是主优化目标，比个股更稳定。
    groups 通常直接传 experiment.TARGET_GROUPS。
    """
    import random
    from timesfm_cn_forecast.setup import get_group_symbols

    group_results = []
    for group in groups:
        symbols = get_group_symbols(group, min_days=min_days)
        if not symbols:
            print(f"[{group}] 未找到成分股，跳过。")
            continue

        if sample_size and sample_size < len(symbols):
            random.seed(42)
            symbols = random.sample(symbols, sample_size)

        group_syms_full = get_group_symbols(group, min_days=min_days)
        stock_results = evaluate_group(
            symbols=symbols,
            group=group,
            base_task_dir=base_task_dir,
            group_symbols=group_syms_full,
            timeout_seconds=timeout_seconds,
            log_path=log_path,
            notes=notes,
        )

        keep = [r for r in stock_results if r.status == "keep"]
        stats = calculate_group_score([r.roi_score for r in keep])

        gr = GroupResult(
            group=group,
            mean_roi_score=stats["mean"],
            median_roi_score=stats["median"],
            std_roi_score=stats["std"],
            min_roi_score=stats["min"],
            max_roi_score=stats["max"],
            n_stocks=stats["count"],
            n_total=len(stock_results),
            stock_results=stock_results,
        )
        group_results.append(gr)
        print(
            f"[{group}] mean={gr.mean_roi_score:.4f}  median={gr.median_roi_score:.4f}"
            f"  std={gr.std_roi_score:.4f}  n={gr.n_stocks}/{gr.n_total}"
        )

    group_results.sort(key=lambda g: g.mean_roi_score, reverse=True)
    return group_results


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _make_result(
    symbol: str, group: str,
    result: Optional[ExperimentResult],
    status: str, description: str,
) -> StockResult:
    return StockResult(
        symbol=symbol, group=group,
        roi_score=0.0, roi=0.0, win_rate=0.0,
        horizon=1, avg_return=0.0, rmse=999.0,
        status=status, description=description,
    )
