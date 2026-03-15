"""
log.py — 固定日志管理（不修改）。

负责 results.tsv 读写和 Top-K CSV 输出。
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from timesfm_autoresearch.evaluate import StockResult

HEADER = "timestamp\tsymbol\tgroup\thorizon\troi\twin_rate\troi_score\trmse\tstatus\tdescription"


def init_log(log_path: str) -> None:
    """初始化 results.tsv，如果不存在则创建并写入表头。"""
    p = Path(log_path)
    if not p.exists():
        p.write_text(HEADER + "\n", encoding="utf-8")


def append_result(log_path: str, result: StockResult, timestamp: Optional[str] = None) -> None:
    """追加一条股票评估结果到 results.tsv。"""
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    line = (
        f"{ts}\t{result.symbol}\t{result.group}\t{result.horizon}\t"
        f"{result.roi:.6f}\t{result.win_rate:.4f}\t{result.roi_score:.4f}\t"
        f"{result.rmse:.4f}\t{result.status}\t{result.description}"
    )
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_round_separator(log_path: str, round_num: int, best_roi_score: float) -> None:
    """在 results.tsv 中追加轮次分隔行。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    line = f"{ts}\t---ROUND_END---\t-\t-\t-\t-\t{best_roi_score:.4f}\t-\t-\tRound {round_num} ended, best={best_roi_score:.4f}"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_top_k_csv(
    results: List[StockResult],
    output_path: str,
    k: int = 10,
    min_roi_score: float = float("-inf"),
) -> None:
    """
    将 status="keep" 且 roi_score >= min_roi_score 的结果按 roi_score 降序写入 CSV。
    只保留前 k 条。
    """
    filtered = [r for r in results if r.status == "keep" and r.roi_score >= min_roi_score]
    filtered.sort(key=lambda r: r.roi_score, reverse=True)
    top = filtered[:k]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "symbol", "group", "roi_score", "roi", "win_rate", "horizon", "avg_return", "rmse"])
        for i, r in enumerate(top, 1):
            writer.writerow([i, r.symbol, r.group, r.roi_score, r.roi, r.win_rate, r.horizon, r.avg_return, r.rmse])


def print_top_k_table(results: List[StockResult], k: int = 10) -> None:
    """打印 Top-K 结果表格到 stdout。"""
    filtered = [r for r in results if r.status == "keep"]
    filtered.sort(key=lambda r: r.roi_score, reverse=True)
    top = filtered[:k]

    print(f"\n{'Rank':<5} {'Symbol':<10} {'Group':<20} {'ROI_Score':<12} {'ROI':<10} {'WinRate':<10} {'RMSE':<8}")
    print("-" * 80)
    for i, r in enumerate(top, 1):
        print(f"{i:<5} {r.symbol:<10} {r.group:<20} {r.roi_score:<12.4f} {r.roi:<10.4f} {r.win_rate:<10.4f} {r.rmse:<8.4f}")
