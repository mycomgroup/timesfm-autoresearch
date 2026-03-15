#!/usr/bin/env python3
"""分组训练 + 评估：用 experiment.py 的策略对一个指数分组跑完整实验。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from timesfm_cn_forecast.config import INDEX_DUCKDB
from timesfm_autoresearch.evaluate import evaluate_group
from timesfm_autoresearch.setup import get_group_symbols
from timesfm_autoresearch.log import init_log, append_result, append_round_separator, write_top_k_csv, print_top_k_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Group eval runner (uses experiment.py strategy)")
    parser.add_argument("--group",        type=str, required=True, help="指数代码，如 HS300")
    parser.add_argument("--sample-size",  type=int, default=None,  help="随机抽样股票数（默认全量）")
    parser.add_argument("--min-days",     type=int, default=200,   help="最少历史天数")
    parser.add_argument("--output-dir",   type=str, default="outputs/eval", help="输出目录")
    parser.add_argument("--log",          type=str, default="results.tsv",  help="日志文件路径")
    parser.add_argument("--round",        type=int, default=1,     help="实验轮次编号（用于日志分隔）")
    parser.add_argument("--timeout",      type=int, default=600,   help="单只股票超时秒数")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    init_log(args.log)

    symbols = get_group_symbols(args.group, min_days=args.min_days)
    if not symbols:
        print(f"未找到 {args.group} 的成分股，退出。")
        return

    if args.sample_size and args.sample_size < len(symbols):
        random.seed(42)
        symbols = random.sample(symbols, args.sample_size)

    # group 模式时把全量成分股传给 evaluate（experiment.py 里 TRAIN_SOURCE="group" 时会用到）
    group_symbols = get_group_symbols(args.group, min_days=args.min_days)

    print(f"\n[{args.group}] 实验评估：{len(symbols)} 只股票  (round={args.round})\n")

    results = evaluate_group(
        symbols=symbols,
        group=args.group,
        base_task_dir=output_dir,
        group_symbols=group_symbols,
        timeout_seconds=args.timeout,
    )

    for r in results:
        print(f"  {r.symbol}: status={r.status}  roi_score={r.roi_score:.4f}  win_rate={r.win_rate:.2f}")
        append_result(args.log, r)

    keep = [r for r in results if r.status == "keep"]
    best = max((r.roi_score for r in keep), default=0.0)
    append_round_separator(args.log, args.round, best)

    print_top_k_table(results, k=10)

    csv_path = output_dir / f"eval_{args.group}_round{args.round}.csv"
    write_top_k_csv(results, str(csv_path), k=len(results))
    print(f"\n结果已保存至 {csv_path}  best_roi_score={best:.4f}")


if __name__ == "__main__":
    main()
