#!/usr/bin/env python3
"""
独立生产级每日收盘信号引擎：ETF 5日分批波动率目标动量轮动 (V3 · 例行加固版)

零外部仓库依赖（仅需标准库 + numpy + pandas），与 etf_rp_runner.py 及
joinquant_etf_rp_rotation_v3_final.py 保持逐日位级一致：
  - 按自然年分段拉取腾讯财经双节点前复权 (qfq) 12 只 ETF 日线，彻底消除跨年截断
  - 交易日并集对齐 + 单标的停牌容错（缺行仅 ffill 收盘价、绝不 bfill、成交量置 0 触发停牌拦截）
  - 数据完整性与北京时间新鲜度门禁（自动识别休市/未落盘/异常跳变，防空表崩溃与满盘回退）
  - 输出 O2_Top2_DualConfirm（V3 默认）与 O4_Top3_VolFloor_Dual（低回撤）两档目标仓位、
    较上日权重变化（Delta%）及次日开盘先卖后买指令，落盘 CSV / Markdown / JSON
"""

from __future__ import annotations

import argparse
import errno
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

ETF12: List[Tuple[str, str]] = [
    ("sh510300", "沪深300ETF"),
    ("sh510500", "中证500ETF"),
    ("sh510880", "红利ETF"),
    ("sh511010", "国债ETF"),
    ("sh512010", "医药ETF"),
    ("sh512480", "半导体ETF"),
    ("sh512880", "证券ETF"),
    ("sh513100", "纳指ETF"),
    ("sh518880", "黄金ETF"),
    ("sh588000", "科创50ETF"),
    ("sz159915", "创业板ETF"),
    ("sz159928", "消费ETF"),
]
BOND_SYMBOL = "sh511010"

SIGNAL_COLUMNS = [
    "Preset", "SignalDate", "PrevDate", "Symbol", "Name",
    "TargetWeight%", "PrevWeight%", "Delta%", "Action", "PausedNote",
    "LastClose", "Ret1d%", "Ret20d%", "AboveMA20", "AboveMA60",
]


@dataclass(frozen=True)
class V3Config:
    key: str
    name: str
    top_k: int = 2
    target_vol: float = 0.15
    mom_win: int = 20
    ma_short: int = 20
    ma_long: int = 60
    n_tranches: int = 5
    min_trade_diff: float = 0.02
    cash_buffer: float = 0.005
    use_dual_ma_confirm: bool = True
    use_vol_floor: bool = False


PRESETS: List[V3Config] = [
    V3Config("O2_Balanced", "O2_Top2_DualConfirm", top_k=2, use_dual_ma_confirm=True, use_vol_floor=False),
    V3Config("O4_LowDD", "O4_Top3_VolFloor_Dual", top_k=3, use_dual_ma_confirm=True, use_vol_floor=True),
]


def _fetch_tencent_qfq_chunk(symbol: str, start_date: str, end_date: str, retries: int = 3) -> Tuple[List[dict], str]:
    """拉取单个自然年区间的前复权日线（双域名容错）。"""
    urls = [
        f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param={symbol},day,{start_date},{end_date},320,qfq",
        f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={symbol},day,{start_date},{end_date},320,qfq",
    ]
    last_err: Exception | None = None
    for attempt in range(retries):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                node = payload.get("data", {}).get(symbol, {})
                if node.get("qfqday"):
                    bars, field = node["qfqday"], "qfqday"
                elif node.get("day"):
                    # 腾讯 newfqkline?param=...,qfq 对无分红/拆股标的直接返回 day 字段（本身即前复权）
                    bars, field = node["day"], "day(no_div)"
                else:
                    bars, field = [], "empty"
                rows = []
                for b in bars:
                    if len(b) < 6:
                        continue
                    rows.append({
                        "date": pd.to_datetime(b[0]),
                        "open": float(b[1]),
                        "close": float(b[2]),
                        "high": float(b[3]),
                        "low": float(b[4]),
                        "volume": float(b[5]),
                    })
                return rows, field
            except Exception as exc:
                last_err = exc
        time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch qfq bars for {symbol} ({start_date}~{end_date}): {last_err}")


def fetch_tencent_qfq(symbol: str, years: List[int], retries: int = 3) -> Tuple[pd.DataFrame, str]:
    """按自然年分段拉取并去重合并，彻底规避跨年或单次 320 根上限截断。"""
    all_rows: List[dict] = []
    fields_used: List[str] = []
    for yr in years:
        rows, field = _fetch_tencent_qfq_chunk(symbol, f"{yr}-01-01", f"{yr}-12-31", retries=retries)
        all_rows.extend(rows)
        if field != "empty":
            fields_used.append(field)
    if not all_rows:
        raise RuntimeError(f"{symbol} returned 0 bars across years={years}")
    df = pd.DataFrame(all_rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if len(df) < 66:
        raise RuntimeError(f"{symbol} insufficient bars: {len(df)}")
    field_tag = "qfqday" if "qfqday" in fields_used else (fields_used[-1] if fields_used else "unknown")
    return df, field_tag


def align_universe_bars(
    raw_frames: Dict[str, pd.DataFrame],
    symbols: List[str],
    min_active_ratio: float = 0.75,
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, List[str], List[str]]:
    """
    安全对齐 12 只 ETF 日线矩阵：
      - 以全池交易日并集为基准（仅保留当日至少 min_active_ratio 标的活跃的交易日，过滤脏日期）
      - 单只 ETF 临时停牌缺失日：收盘价仅允许前向填充 ffill（绝不 bfill 伪造历史），成交量置 0.0
      - 检测任意标的单日绝对涨跌幅 > 25% 的异常跳变
    """
    date_counts: Dict[pd.Timestamp, int] = {}
    for sym in symbols:
        for d in pd.DatetimeIndex(raw_frames[sym]["date"]).unique():
            date_counts[d] = date_counts.get(d, 0) + 1

    min_active = max(1, int(np.ceil(len(symbols) * min_active_ratio)))
    valid_dates = pd.DatetimeIndex(sorted(d for d, cnt in date_counts.items() if cnt >= min_active))

    # 裁剪掉任意标的尚未上市（出现 NaN 无法仅靠 ffill 填充）的最早期日期，绝不使用 bfill
    first_valid_dates = [pd.DatetimeIndex(raw_frames[s]["date"]).min() for s in symbols]
    common_start = max(first_valid_dates)
    valid_dates = valid_dates[valid_dates >= common_start]

    if len(valid_dates) < 66:
        raise RuntimeError(f"Aligned calendar too short: {len(valid_dates)}")

    T, N = len(valid_dates), len(symbols)
    close_m = np.zeros((T, N), dtype=np.float64)
    vol_m = np.zeros((T, N), dtype=np.float64)
    anomalies: List[str] = []
    paused_latest: List[str] = []
    latest_d = valid_dates[-1]

    for j, sym in enumerate(symbols):
        sub = raw_frames[sym].set_index("date").reindex(valid_dates)
        missing_mask = sub["close"].isna().to_numpy()
        c_series = sub["close"].ffill()
        if c_series.isna().any():
            raise RuntimeError(f"{sym} still contains NaN after ffill (refusing bfill)")
        v_series = sub["volume"].fillna(0.0).copy()
        v_series.iloc[missing_mask] = 0.0

        close_m[:, j] = c_series.to_numpy(dtype=np.float64)
        vol_m[:, j] = v_series.to_numpy(dtype=np.float64)

        if bool(vol_m[-1, j] <= 0.0) or (latest_d not in raw_frames[sym]["date"].values):
            paused_latest.append(sym)

        daily_ret = np.diff(close_m[:, j]) / np.maximum(close_m[:-1, j], 1e-8)
        max_jump = float(np.max(np.abs(daily_ret))) if len(daily_ret) else 0.0
        if max_jump > 0.25:
            anomalies.append(f"{sym} max_abs_daily_ret={max_jump * 100:.1f}%")

    return valid_dates, close_m, vol_m, paused_latest, anomalies


def compute_single_tranche(
    close_hist: np.ndarray,
    risky_idx: List[int],
    bond_idx: int,
    cfg: V3Config,
    paused_mask: np.ndarray | None = None,
) -> np.ndarray:
    """严格仅使用 close_hist (L x N, 截止当日收盘) 计算单个子仓目标权重。"""
    L, N = close_hist.shape
    w = np.zeros(N, dtype=np.float64)
    if L < cfg.ma_long + 1:
        if paused_mask is None or not bool(paused_mask[bond_idx]):
            w[bond_idx] = 1.0
        return w

    scores: Dict[int, float] = {}
    ann_vols: Dict[int, float] = {}
    trend_ok: Dict[int, bool] = {}

    for j in risky_idx:
        if paused_mask is not None and bool(paused_mask[j]):
            continue
        c = close_hist[:, j]
        if c[-1] <= 0.0 or c[-1 - cfg.mom_win] <= 0.0:
            continue
        rets20 = np.diff(c[-(cfg.mom_win + 1):]) / np.maximum(c[-(cfg.mom_win + 1):-1], 1e-8)
        vol20 = float(np.std(rets20, ddof=1)) + 1e-8
        ret20 = float(c[-1] / c[-1 - cfg.mom_win] - 1.0)

        if cfg.use_vol_floor:
            rets60 = np.diff(c[-(cfg.ma_long + 1):]) / np.maximum(c[-(cfg.ma_long + 1):-1], 1e-8)
            vol60 = float(np.std(rets60, ddof=1)) + 1e-8
            eff_vol = max(vol20, vol60)
        else:
            eff_vol = vol20

        ma_l = float(np.mean(c[-cfg.ma_long:]))
        ma_s = float(np.mean(c[-cfg.ma_short:]))
        ok = bool(c[-1] >= ma_l)
        if cfg.use_dual_ma_confirm:
            ok = ok and bool(c[-1] >= ma_s)

        scores[j] = ret20 / vol20
        ann_vols[j] = max(eff_vol * np.sqrt(252.0), 0.05)
        trend_ok[j] = ok

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: cfg.top_k]
    for j, sc in ranked:
        if sc > 0.0 and trend_ok.get(j, False):
            w[j] = min(1.0 / cfg.top_k, (cfg.target_vol / cfg.top_k) / ann_vols[j])

    used = float(np.sum(w))
    if used > 1.0:
        w /= used
        used = 1.0

    bond_paused = paused_mask is not None and bool(paused_mask[bond_idx])
    if not bond_paused:
        w[bond_idx] = max(0.0, 1.0 - used)
    return w


def compute_stagger_weights_at(
    close_m: np.ndarray,
    vol_m: np.ndarray,
    risky_idx: List[int],
    bond_idx: int,
    cfg: V3Config,
    end_idx: int,
) -> np.ndarray:
    """计算截止 end_idx (inclusive) 的 5 日分批目标权重（含 0.5% 现金缓冲）。"""
    tranches = []
    for k in range(cfg.n_tranches):
        t = end_idx - cfg.n_tranches + 1 + k
        tranches.append(
            compute_single_tranche(
                close_m[: t + 1],
                risky_idx,
                bond_idx,
                cfg,
                paused_mask=(vol_m[t] <= 0.0),
            )
        )
    agg = np.mean(tranches, axis=0)
    s = float(np.sum(agg))
    if s > 1e-8:
        agg = agg * (1.0 - cfg.cash_buffer) / s
    return agg


def classify_action(cur_w: float, prev_w: float, min_diff: float, paused: bool) -> Tuple[str, str]:
    diff = cur_w - prev_w
    if cur_w < 1e-4 and prev_w >= 1e-4:
        act = "清仓卖出"
    elif diff <= -min_diff:
        act = "减仓卖出"
    elif diff >= min_diff:
        act = "买入/加仓"
    elif cur_w >= 1e-4:
        act = "维持不变（<2%阈值）"
    else:
        act = "空仓观望"
    note = "今日停牌（明日留意复牌）" if (paused and act != "空仓观望") else ""
    return act, note


def build_preset_signal_df(
    dates: pd.DatetimeIndex,
    symbols: List[str],
    name_map: Dict[str, str],
    close_m: np.ndarray,
    vol_m: np.ndarray,
    risky_idx: List[int],
    bond_idx: int,
    cfg: V3Config,
) -> pd.DataFrame:
    T = close_m.shape[0]
    w_now = compute_stagger_weights_at(close_m, vol_m, risky_idx, bond_idx, cfg, T - 1)
    w_prev = compute_stagger_weights_at(close_m, vol_m, risky_idx, bond_idx, cfg, T - 2)

    rows = []
    for j, sym in enumerate(symbols):
        if w_now[j] > 1e-4 or w_prev[j] > 1e-4:
            c = close_m[:, j]
            r1 = (c[-1] / c[-2] - 1.0) * 100.0
            r20 = (c[-1] / c[-21] - 1.0) * 100.0
            ma20 = float(np.mean(c[-20:]))
            ma60 = float(np.mean(c[-60:]))
            paused = bool(vol_m[-1, j] <= 0.0)
            act, note = classify_action(float(w_now[j]), float(w_prev[j]), cfg.min_trade_diff, paused)
            rows.append({
                "Preset": cfg.name,
                "SignalDate": dates[-1].strftime("%Y-%m-%d"),
                "PrevDate": dates[-2].strftime("%Y-%m-%d"),
                "Symbol": sym,
                "Name": name_map[sym],
                "TargetWeight%": round(float(w_now[j]) * 100.0, 2),
                "PrevWeight%": round(float(w_prev[j]) * 100.0, 2),
                "Delta%": round(float(w_now[j] - w_prev[j]) * 100.0, 2),
                "Action": act,
                "PausedNote": note,
                "LastClose": round(float(c[-1]), 3),
                "Ret1d%": round(float(r1), 2),
                "Ret20d%": round(float(r20), 2),
                "AboveMA20": bool(c[-1] >= ma20),
                "AboveMA60": bool(c[-1] >= ma60),
            })
    if not rows:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    return pd.DataFrame(rows, columns=SIGNAL_COLUMNS).sort_values(
        ["TargetWeight%", "PrevWeight%"], ascending=False
    ).reset_index(drop=True)


def build_universe_snapshot(
    symbols: List[str],
    name_map: Dict[str, str],
    close_m: np.ndarray,
    vol_m: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for j, sym in enumerate(symbols):
        c = close_m[:, j]
        rets20 = np.diff(c[-21:]) / np.maximum(c[-21:-1], 1e-8)
        vol20 = float(np.std(rets20, ddof=1)) + 1e-8
        ret20 = float(c[-1] / c[-21] - 1.0)
        ret1 = float(c[-1] / c[-2] - 1.0)
        ma20 = float(np.mean(c[-20:]))
        ma60 = float(np.mean(c[-60:]))
        is_bond = sym == BOND_SYMBOL
        rows.append({
            "Role": "避险底仓" if is_bond else "风险池",
            "Symbol": sym,
            "Name": name_map[sym],
            "Close": round(float(c[-1]), 3),
            "Ret1d%": round(ret1 * 100.0, 2),
            "Ret20d%": round(ret20 * 100.0, 2),
            "AnnVol20%": round(vol20 * np.sqrt(252.0) * 100.0, 1),
            "MomScore": round(ret20 / vol20, 2),
            "AboveMA20": bool(c[-1] >= ma20),
            "AboveMA60": bool(c[-1] >= ma60),
            "Paused": bool(vol_m[-1, j] <= 0.0),
            "_sort_group": 1 if is_bond else 0,
        })
    df = pd.DataFrame(rows).sort_values(["_sort_group", "MomScore"], ascending=[True, False]).drop(columns=["_sort_group"]).reset_index(drop=True)
    return df


def _write_outputs_with_fallback(
    preferred_dir: Path,
    latest_date_str: str,
    combined_df: pd.DataFrame,
    md_text: str,
    summary_payload: dict,
) -> Tuple[Path, Path, Path]:
    """写入 CSV / MD / JSON，若目标磁盘空间不足 (ENOSPC) 自动回退 /dev/shm/daily_v3_live。"""
    candidates = [preferred_dir]
    fallback = Path("/dev/shm/daily_v3_live")
    if preferred_dir.resolve() != fallback.resolve():
        candidates.append(fallback)

    last_err: Exception | None = None
    for out_dir in candidates:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            csv_path = out_dir / f"etf_v3_signal_{latest_date_str}.csv"
            md_path = out_dir / f"etf_v3_report_{latest_date_str}.md"
            json_path = out_dir / "etf_v3_latest.json"

            combined_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            md_path.write_text(md_text, encoding="utf-8")
            payload = dict(summary_payload)
            payload["csv_path"] = str(csv_path)
            payload["md_path"] = str(md_path)
            payload["out_dir"] = str(out_dir)
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return csv_path, md_path, json_path
        except OSError as exc:
            last_err = exc
            if exc.errno == errno.ENOSPC:
                continue
            raise
    raise RuntimeError(f"Unable to write outputs to any directory: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ETF V3 Daily Live Signal Runner (Hardened)")
    parser.add_argument("--out-dir", default="/tmp/daily_v3_live", help="Output directory (auto-falls back to /dev/shm on ENOSPC)")
    args = parser.parse_args()

    now_bj = datetime.now(ZoneInfo("Asia/Shanghai"))
    bj_today_str = now_bj.strftime("%Y-%m-%d")
    years = [now_bj.year - 1, now_bj.year]

    symbols = [s for s, _ in ETF12]
    name_map = dict(ETF12)

    raw_frames: Dict[str, pd.DataFrame] = {}
    field_tags: Dict[str, str] = {}
    fetch_errors: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_map = {pool.submit(fetch_tencent_qfq, sym, years): sym for sym in symbols}
        for fut in as_completed(fut_map):
            sym = fut_map[fut]
            try:
                df, ftag = fut.result()
                raw_frames[sym] = df
                field_tags[sym] = ftag
            except Exception as exc:
                fetch_errors[sym] = str(exc)

    if fetch_errors:
        print(f"STATUS=DATA_ERROR | fetch_errors={fetch_errors}", file=sys.stderr)
        sys.exit(2)

    dates, close_m, vol_m, paused_latest, anomalies = align_universe_bars(raw_frames, symbols)
    T, N = close_m.shape
    latest_date_str = dates[-1].strftime("%Y-%m-%d")
    prev_date_str = dates[-2].strftime("%Y-%m-%d")

    status = "LIVE_UPDATED" if latest_date_str == bj_today_str else "MARKET_HOLIDAY_OR_NOT_YET_CLOSED"
    if anomalies:
        status = "DATA_ANOMALY"

    bond_idx = symbols.index(BOND_SYMBOL)
    risky_idx = [i for i in range(N) if i != bond_idx]

    sig_frames = [
        build_preset_signal_df(dates, symbols, name_map, close_m, vol_m, risky_idx, bond_idx, cfg)
        for cfg in PRESETS
    ]
    combined_df = pd.concat(sig_frames, ignore_index=True) if any(len(df) > 0 for df in sig_frames) else pd.DataFrame(columns=SIGNAL_COLUMNS)
    snap_df = build_universe_snapshot(symbols, name_map, close_m, vol_m)

    md_lines = [
        f"# ETF 5日分批波动率目标动量轮动 (V3) 盘后目标权重日报 — {latest_date_str}",
        "",
        f"- **运行状态**：`{status}`（北京时间今日 `{bj_today_str}`，最新对齐收盘日 `{latest_date_str}`，上一交易日 `{prev_date_str}`）",
        f"- **数据质检**：`{len(raw_frames)}/{len(symbols)}` 前复权 (`qfq`) 完整对齐（共 `{T}` 个交易日）"
        + (f"；当日停牌/缺行 `{paused_latest}`（已按停牌跳过处理）" if paused_latest else "；12 只标的当日均正常交易")
        + (f"；异常跳变 `{anomalies}`" if anomalies else "；无 >25% 异常跳变"),
        "- **执行规则**：次一交易日开盘严格**先卖后买**，保留 **0.50%** 现金缓冲（目标仓位上限 99.50%），单标的权重变动 `< 2.0%` 跳过防碎单。",
        "",
    ]

    for cfg, df_sig in zip(PRESETS, sig_frames):
        action_rows = df_sig[df_sig["Action"].isin(["清仓卖出", "减仓卖出", "买入/加仓"])]
        has_trade = len(action_rows) > 0
        paused_rows = df_sig[df_sig["PausedNote"] != ""]
        paused_msg = f"（含停牌提示 {len(paused_rows)} 只）" if len(paused_rows) > 0 else ""
        md_lines.append(f"## {cfg.name}（{'V3 默认均衡版' if cfg.key == 'O2_Balanced' else '低回撤版'}）")
        md_lines.append(
            f"- **明日开盘动作**：{'触发调仓（先卖后买）' if has_trade else '无需调仓（所有变动均未达 2% 阈值），维持现有持仓'}{paused_msg}"
        )
        md_lines.append("")
        md_lines.append("| 标的 | 代码 | 目标权重 | 上日权重 | 变动 | 明日开盘指令 | 收盘价 | 20日涨幅 | 均线状态 |")
        md_lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |")
        cash_w = max(0.0, round(100.0 - float(df_sig["TargetWeight%"].sum()), 2)) if len(df_sig) > 0 else 100.0
        prev_cash_w = max(0.0, round(100.0 - float(df_sig["PrevWeight%"].sum()), 2)) if len(df_sig) > 0 else 100.0
        for _, r in df_sig.iterrows():
            ma_str = f"MA20:{'✓' if r['AboveMA20'] else '✗'} MA60:{'✓' if r['AboveMA60'] else '✗'}"
            act_disp = f"{r['Action']} · {r['PausedNote']}" if r["PausedNote"] else r["Action"]
            md_lines.append(
                f"| {r['Name']} | `{r['Symbol']}` | {r['TargetWeight%']:.2f}% | {r['PrevWeight%']:.2f}% | "
                f"{r['Delta%']:+.2f}% | {act_disp} | {r['LastClose']:.3f} | {r['Ret20d%']:+.2f}% | {ma_str} |"
            )
        md_lines.append(
            f"| 现金缓冲 | — | {cash_w:.2f}% | {prev_cash_w:.2f}% | {cash_w - prev_cash_w:+.2f}% | 预留防超买 | — | — | — |"
        )
        md_lines.append("")

    md_lines.append("## 12 只 ETF 动量与趋势诊断快照")
    md_lines.append("")
    md_lines.append("| 角色 | 标的 | 代码 | 收盘价 | 当日涨跌 | 20日涨幅 | 20日年化波 | 风险调整动量 | MA20 | MA60 | 停牌 |")
    md_lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
    for _, r in snap_df.iterrows():
        md_lines.append(
            f"| {r['Role']} | {r['Name']} | `{r['Symbol']}` | {r['Close']:.3f} | {r['Ret1d%']:+.2f}% | {r['Ret20d%']:+.2f}% | "
            f"{r['AnnVol20%']:.1f}% | {r['MomScore']:+.2f} | {'✓' if r['AboveMA20'] else '✗'} | "
            f"{'✓' if r['AboveMA60'] else '✗'} | {'是' if r['Paused'] else '否'} |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)

    summary_payload = {
        "status": status,
        "beijing_today": bj_today_str,
        "latest_market_date": latest_date_str,
        "prev_market_date": prev_date_str,
        "coverage": f"{len(raw_frames)}/{len(symbols)}",
        "aligned_bars": T,
        "paused_latest": paused_latest,
        "anomalies": anomalies,
        "field_tags": field_tags,
    }
    csv_path, md_path, json_path = _write_outputs_with_fallback(
        Path(args.out_dir), latest_date_str, combined_df, md_text, summary_payload
    )

    final_summary = json.loads(json_path.read_text(encoding="utf-8"))
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
