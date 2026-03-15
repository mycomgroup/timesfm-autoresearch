"""
log.py — 固定日志管理（不修改）。

负责 results.tsv / configs.tsv 读写和 Top-K CSV 输出。
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from timesfm_autoresearch.evaluate import StockResult

HEADER = "timestamp\tsymbol\tgroup\thorizon\troi\twin_rate\troi_score\trmse\tstatus\tdescription"
CONFIG_HEADER = "timestamp\tround_num\tconfig_json\tnotes"


def init_log(log_path: str) -> None:
    """初始化 results.tsv 和 configs.tsv，如果不存在则创建并写入表头。"""
    p = Path(log_path)
    if not p.exists():
        p.write_text(HEADER + "\n", encoding="utf-8")

    config_path = Path(log_path).with_suffix("").parent / "configs.tsv"
    if not config_path.exists():
        config_path.write_text(CONFIG_HEADER + "\n", encoding="utf-8")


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


def append_round_config(
    log_path: str,
    round_num: int,
    config: Dict[str, Any],
    notes: str = "",
) -> None:
    """
    将本轮实验配置写入 configs.tsv，便于追溯每轮探索了什么。

    Args:
        log_path:  results.tsv 的路径（configs.tsv 会放在同目录）
        round_num: 轮次编号
        config:    超参数字典，例如：
                   {
                     "FEATURE_SET": "basic",
                     "CONTEXT_LEN": 60,
                     "TRAIN_DAYS": 60,
                     "HORIZON": 1,
                     "TEST_DAYS": 60,
                     "TRAIN_SOURCE": "single",
                     "model": "Ridge(alpha=0.1)",
                   }
        notes:     本轮改动说明，如 "尝试 Ridge alpha=0.2，对比上轮 0.1"
    """
    config_path = Path(log_path).parent / "configs.tsv"
    if not config_path.exists():
        config_path.write_text(CONFIG_HEADER + "\n", encoding="utf-8")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_json = json.dumps(config, ensure_ascii=False)
    # notes 中的 tab/换行替换掉，避免破坏 TSV 格式
    notes_clean = notes.replace("\t", " ").replace("\n", " ")
    line = f"{ts}\t{round_num}\t{config_json}\t{notes_clean}"
    with open(config_path, "a", encoding="utf-8") as f:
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
