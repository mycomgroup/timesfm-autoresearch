#!/usr/bin/env python3
"""
本地完整可运行终版引擎：跨资产/行业 ETF 5日分批波动率目标动量轮动 (V3)

与 strategies/joinquant_etf_rp_rotation_v3_final.py 保持完全一致的逐日执行语义：
  - 5 日等权分批轮换 (Stagger5)
  - 20 日风险调整动量 Top-K + 双均线趋势确认 (MA20 & MA60) + 15% 波动率目标 + 国债 ETF 避险
  - 严格先卖后买 + 0.5% 现金缓冲 (max_alloc <= 0.995) + 最小调仓阈值 2% + 停牌/涨跌停拦截
  - 输出：完整样本外回测统计、延迟/费率压力测试、实时最新一期目标持仓权重与净值回撤图
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class V3Config:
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


PRESETS = {
    "O2_Balanced": V3Config("O2_Top2_DualConfirm", top_k=2, use_dual_ma_confirm=True, use_vol_floor=False),
    "O4_LowDD":    V3Config("O4_Top3_VolFloor_Dual", top_k=3, use_dual_ma_confirm=True, use_vol_floor=True),
}


def _calc_portfolio_stats(net: np.ndarray, bench: np.ndarray) -> Dict[str, float]:
    """计算组合累计收益、超额收益、年化夏普与最大回撤（百分比口径）。"""
    net = np.asarray(net, dtype=np.float64)
    bench = np.asarray(bench, dtype=np.float64)
    if len(net) == 0:
        return {"CumRet": 0.0, "BenchCumRet": 0.0, "ExcessCumRet": 0.0, "Sharpe": 0.0, "MaxDD": 0.0}
    eq = np.cumprod(1.0 + net)
    eq_b = np.cumprod(1.0 + bench)
    cum_ret = float(eq[-1] - 1.0) * 100.0
    bench_ret = float(eq_b[-1] - 1.0) * 100.0
    std = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    sharpe = float(np.mean(net) / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
    peaks = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    max_dd = float(np.min(eq / peaks - 1.0)) * 100.0
    return {
        "CumRet": cum_ret,
        "BenchCumRet": bench_ret,
        "ExcessCumRet": cum_ret - bench_ret,
        "Sharpe": sharpe,
        "MaxDD": max_dd,
    }


def _block_bootstrap_excess(
    net: np.ndarray,
    bench: np.ndarray,
    block_size: int = 10,
    n_trials: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Circular block bootstrap 检验组合日超额收益均值的显著性 (单侧 p-value)。"""
    diff = np.asarray(net, dtype=np.float64) - np.asarray(bench, dtype=np.float64)
    n = len(diff)
    if n < 2:
        return {"mean_excess": 0.0, "p_value": 1.0}
    obs_mean = float(np.mean(diff))
    centered = diff - obs_mean
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    ge_count = 0
    for _ in range(n_trials):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_size)) % n for s in starts])[:n]
        if float(np.mean(centered[idx])) >= obs_mean:
            ge_count += 1
    return {"mean_excess": obs_mean, "p_value": float((ge_count + 1) / (n_trials + 1))}


def compute_single_tranche(
    close_hist: np.ndarray,
    risky_idx: List[int],
    bond_idx: int,
    cfg: V3Config,
    paused_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    严格仅使用 close_hist (shape: L x N, 截止当日收盘) 计算单个子仓的目标权重。
    保证零未来函数、权重非负且和 <= 1.0。
    """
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


def simulate_v3_exact(
    close_m: np.ndarray,
    open_m: np.ndarray,
    vol_m: np.ndarray,
    risky_idx: List[int],
    bond_idx: int,
    bench_w: np.ndarray,
    cfg: V3Config,
    t0: int,
    t1: int,
    delay: int = 1,
    cost_bps: float = 10.0,
) -> Dict[str, object]:
    """
    与聚宽 V3 终版逐日完全对齐的本地仿真引擎：
      - 严格先卖后买 + 0.5% 现金缓冲 + 等比买单缩放 + 停牌/涨跌停拦截
    """
    T, N = close_m.shape
    one_way = cost_bps / 1e4
    tranches: List[np.ndarray] = []
    cur_w = np.zeros(N, dtype=np.float64)

    nets, bens, turns, allocs = [], [], [], []
    w_hist = []
    max_cap = 1.0 - cfg.cash_buffer

    for step_idx, t in enumerate(range(t0, t1)):
        exec_t = t + delay
        next_t = exec_t + 1
        paused_sig = vol_m[t] <= 0.0
        new_tr = compute_single_tranche(close_m[: t + 1], risky_idx, bond_idx, cfg, paused_mask=paused_sig)

        if step_idx == 0:
            tranches = [new_tr.copy() for _ in range(cfg.n_tranches)]
        else:
            tranches[step_idx % cfg.n_tranches] = new_tr.copy()

        agg_w = np.mean(tranches, axis=0)
        s_agg = float(np.sum(agg_w))
        if s_agg > 1.0:
            agg_w /= s_agg

        # 1. 先执行清仓与减仓（拦截停牌/一字跌停）
        nw = cur_w.copy()
        for j in range(N):
            gap = (open_m[exec_t, j] / close_m[exec_t - 1, j] - 1.0) if close_m[exec_t - 1, j] > 0 else 0.0
            untradable_sell = (vol_m[exec_t, j] <= 0.0) or (gap <= -0.098)
            if agg_w[j] < 1e-4 and cur_w[j] > 0.0:
                if not untradable_sell:
                    nw[j] = 0.0
            elif (cur_w[j] - agg_w[j]) >= cfg.min_trade_diff:
                if not untradable_sell:
                    nw[j] = agg_w[j]

        # 2. 按剩余可用预算 (max_cap - used_after_sell) 缩放买单（拦截停牌/一字涨停）
        buy_deltas = np.zeros(N, dtype=np.float64)
        for j in range(N):
            gap = (open_m[exec_t, j] / close_m[exec_t - 1, j] - 1.0) if close_m[exec_t - 1, j] > 0 else 0.0
            untradable_buy = (vol_m[exec_t, j] <= 0.0) or (gap >= 0.098)
            if not untradable_buy and (agg_w[j] - nw[j]) >= cfg.min_trade_diff:
                buy_deltas[j] = agg_w[j] - nw[j]

        used_after_sell = float(np.sum(nw))
        free_budget = max(0.0, max_cap - used_after_sell)
        need_buy = float(np.sum(buy_deltas))
        scale = min(1.0, free_budget / need_buy) if need_buy > 1e-8 else 0.0

        for j in range(N):
            if buy_deltas[j] * scale >= 0.005:
                nw[j] += buy_deltas[j] * scale

        delta = float(np.sum(np.abs(nw - cur_w)))
        r_vec = np.where(open_m[exec_t] > 0, open_m[next_t] / open_m[exec_t] - 1.0, 0.0)
        r_vec = np.where(np.abs(r_vec) <= 0.5, r_vec, 0.0)

        nets.append(float(np.dot(nw, r_vec)) - one_way * delta)
        bens.append(float(np.dot(bench_w, r_vec)))
        turns.append(delta / 2.0)
        allocs.append(float(np.sum(nw)))
        w_hist.append(nw.copy())
        cur_w = nw

    return {
        "net": np.asarray(nets),
        "bench": np.asarray(bens),
        "turn": float(np.mean(turns)),
        "max_alloc": float(np.max(allocs)) if allocs else 0.0,
        "w_hist": np.asarray(w_hist),
        "last_tranches": tranches,
    }


def generate_live_signal(
    dates: pd.DatetimeIndex,
    symbols: List[str],
    names: Dict[str, str],
    close_m: np.ndarray,
    vol_m: np.ndarray,
    risky_idx: List[int],
    bond_idx: int,
    cfg: V3Config,
) -> pd.DataFrame:
    """使用最近 5 个交易日（含最新收盘日）生成下一交易日开盘的实盘目标权重。"""
    T = close_m.shape[0]
    tranches = []
    for k in range(cfg.n_tranches):
        t = T - cfg.n_tranches + k
        tranches.append(compute_single_tranche(close_m[: t + 1], risky_idx, bond_idx, cfg, paused_mask=(vol_m[t] <= 0.0)))
    agg = np.mean(tranches, axis=0)
    agg = agg * (1.0 - cfg.cash_buffer) / max(float(np.sum(agg)), 1e-8)

    rows = []
    for j, sym in enumerate(symbols):
        if agg[j] > 1e-4:
            c = close_m[:, j]
            r20 = (c[-1] / c[-21] - 1.0) * 100.0
            ma20 = float(np.mean(c[-20:]))
            ma60 = float(np.mean(c[-60:]))
            rows.append({
                "SignalDate": dates[-1].strftime("%Y-%m-%d"),
                "Symbol": sym,
                "Name": names.get(sym, sym),
                "TargetWeight%": round(float(agg[j]) * 100.0, 2),
                "LastClose": round(float(c[-1]), 3),
                "Ret20d%": round(float(r20), 2),
                "AboveMA20": bool(c[-1] >= ma20),
                "AboveMA60": bool(c[-1] >= ma60),
            })
    cols = ["SignalDate", "Symbol", "Name", "TargetWeight%", "LastClose", "Ret20d%", "AboveMA20", "AboveMA60"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).sort_values("TargetWeight%", ascending=False).reset_index(drop=True)


def plot_equity_report(
    oos_dates: pd.DatetimeIndex,
    res_o2: Dict[str, object],
    res_o4: Dict[str, object],
    hold_date: pd.Timestamp,
    out_png: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eq_o2 = np.cumprod(1.0 + res_o2["net"])
    eq_o4 = np.cumprod(1.0 + res_o4["net"])
    eq_b = np.cumprod(1.0 + res_o2["bench"])

    def _dd(eq):
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        return (eq / pk - 1.0) * 100.0

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9.5), gridspec_kw={"height_ratios": [2.2, 1.1, 1.1]})
    fig.patch.set_facecolor("white")

    ax1.plot(oos_dates, eq_o2, label="O2_Top2_DualConfirm (V3 Default)", color="#1a73e8", linewidth=2.0)
    ax1.plot(oos_dates, eq_o4, label="O4_Top3_VolFloor_Dual (Low-DD)", color="#188038", linewidth=1.8)
    ax1.plot(oos_dates, eq_b, label="HS300 ETF Benchmark (510300)", color="#80868b", linewidth=1.4, linestyle="--")
    ax1.axvline(hold_date, color="#d93025", linestyle=":", linewidth=1.4, label="Holdout Start")
    ax1.set_title("ETF Volatility-Targeted Stagger5 Rotation (Real Data, T+1 Open, 10bp)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Cumulative Equity")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", frameon=True)

    ax2.fill_between(oos_dates, _dd(eq_o2), 0, color="#1a73e8", alpha=0.25, label="O2 Drawdown (%)")
    ax2.fill_between(oos_dates, _dd(eq_o4), 0, color="#188038", alpha=0.30, label="O4 Drawdown (%)")
    ax2.plot(oos_dates, _dd(eq_b), color="#80868b", linewidth=1.0, linestyle="--", label="HS300 Drawdown (%)")
    ax2.axvline(hold_date, color="#d93025", linestyle=":", linewidth=1.2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=9)

    df_y = pd.DataFrame({"date": oos_dates, "o2": res_o2["net"], "o4": res_o4["net"], "b": res_o2["bench"]})
    df_y["year"] = df_y["date"].dt.year
    yrs, r_o2, r_o4, r_b = [], [], [], []
    for y, g in df_y.groupby("year"):
        yrs.append(str(y))
        r_o2.append((np.prod(1.0 + g["o2"]) - 1.0) * 100.0)
        r_o4.append((np.prod(1.0 + g["o4"]) - 1.0) * 100.0)
        r_b.append((np.prod(1.0 + g["b"]) - 1.0) * 100.0)
    x = np.arange(len(yrs))
    w = 0.26
    ax3.bar(x - w, r_o2, width=w, color="#1a73e8", label="O2 Annual Return (%)")
    ax3.bar(x,     r_o4, width=w, color="#188038", label="O4 Annual Return (%)")
    ax3.bar(x + w, r_b,  width=w, color="#9aa0a6", label="HS300 Annual Return (%)")
    ax3.axhline(0, color="black", linewidth=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(yrs)
    ax3.set_ylabel("Annual Return (%)")
    ax3.grid(True, axis="y", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def load_pool_from_duckdb(
    db_path: Path, pool: str = "ETF12"
) -> Tuple[pd.DatetimeIndex, List[str], Dict[str, str], np.ndarray, np.ndarray, np.ndarray]:
    """从本地 DuckDB (daily_5y) 加载并对齐 OHLCV 矩阵。"""
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute(
        "SELECT symbol, name, date, open, close, volume FROM daily_5y WHERE pool = ? ORDER BY date, symbol",
        [pool],
    ).df()
    con.close()

    df["date"] = pd.to_datetime(df["date"])
    name_map = dict(df[["symbol", "name"]].drop_duplicates().values.tolist())
    symbols = sorted(name_map.keys())

    raw_frames = {sym: g.sort_values("date").reset_index(drop=True) for sym, g in df.groupby("symbol")}
    from timesfm_autoresearch.run_etf_v3_daily_live import align_universe_bars

    dates, close_m, vol_m, _, _ = align_universe_bars(raw_frames, symbols)
    open_m = np.zeros_like(close_m)
    for j, sym in enumerate(symbols):
        sub = raw_frames[sym].set_index("date").reindex(dates)
        open_m[:, j] = sub["open"].ffill().to_numpy(dtype=np.float64)
    return dates, symbols, name_map, close_m, open_m, vol_m


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Production V3 ETF Rotation Runner")
    parser.add_argument("--pool", default="ETF12", choices=["ETF12", "ETF20"])
    parser.add_argument("--db-path", default="/tmp/data/research_5y.duckdb")
    parser.add_argument("--out-dir", default="/tmp/outputs/local_v3")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dates, symbols, name_map, close_m, open_m, vol_m = load_pool_from_duckdb(Path(args.db_path), args.pool)
    T, N = close_m.shape
    bond_idx = symbols.index("sh511010")
    hs300_idx = symbols.index("sh510300")
    risky_idx = [i for i in range(N) if i != bond_idx]
    bench_w = np.zeros(N)
    bench_w[hs300_idx] = 1.0

    oos_start = 130
    hold_days = min(360, max(60, (T - oos_start - 4) // 3))
    hold_start = T - hold_days - 4
    hold_end = T - 4
    oos_dates = dates[oos_start + 1 : hold_end + 1]

    res_map = {}
    summary = []
    for key, cfg in PRESETS.items():
        r = simulate_v3_exact(close_m, open_m, vol_m, risky_idx, bond_idx, bench_w, cfg, oos_start, hold_end, delay=1, cost_bps=10.0)
        r30 = simulate_v3_exact(close_m, open_m, vol_m, risky_idx, bond_idx, bench_w, cfg, oos_start, hold_end, delay=1, cost_bps=30.0)
        rt2 = simulate_v3_exact(close_m, open_m, vol_m, risky_idx, bond_idx, bench_w, cfg, oos_start, hold_end, delay=2, cost_bps=10.0)
        rt3 = simulate_v3_exact(close_m, open_m, vol_m, risky_idx, bond_idx, bench_w, cfg, oos_start, hold_end, delay=3, cost_bps=10.0)
        res_map[key] = r

        val_n = hold_start - oos_start
        vs = _calc_portfolio_stats(r["net"][:val_n], r["bench"][:val_n])
        hs = _calc_portfolio_stats(r["net"][val_n:], r["bench"][val_n:])
        hs30 = _calc_portfolio_stats(r30["net"][val_n:], r30["bench"][val_n:])
        alls = _calc_portfolio_stats(r["net"], r["bench"])
        bt = _block_bootstrap_excess(r["net"], r["bench"])

        summary.append({
            "Preset": cfg.name,
            "Val_Ret%": round(vs["CumRet"], 1), "Val_Sh": round(vs["Sharpe"], 2), "Val_DD%": round(vs["MaxDD"], 1),
            "Hold_Ret%": round(hs["CumRet"], 1), "Hold_Sh": round(hs["Sharpe"], 2), "Hold_DD%": round(hs["MaxDD"], 1),
            "Hold_Ex30%": round(hs30["ExcessCumRet"], 1),
            "All_Ret%": round(alls["CumRet"], 1), "All_Sh": round(alls["Sharpe"], 2), "All_DD%": round(alls["MaxDD"], 1),
            "T2_Sh": round(_calc_portfolio_stats(rt2["net"], rt2["bench"])["Sharpe"], 2),
            "T3_Sh": round(_calc_portfolio_stats(rt3["net"], rt3["bench"])["Sharpe"], 2),
            "MaxAlloc": round(r["max_alloc"], 4), "Turn": round(r["turn"], 3), "Boot_p": round(bt["p_value"], 3),
        })

    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))
    df_sum.to_csv(out_dir / f"v3_local_summary_{args.pool}.csv", index=False)

    for key, cfg in PRESETS.items():
        sig_df = generate_live_signal(dates, symbols, name_map, close_m, vol_m, risky_idx, bond_idx, cfg)
        sig_df.to_csv(out_dir / f"live_signal_{key}_{args.pool}.csv", index=False)

    png_path = out_dir / f"etf_v3_equity_and_drawdown_{args.pool}.png"
    plot_equity_report(oos_dates, res_map["O2_Balanced"], res_map["O4_LowDD"], dates[hold_start], png_path)


if __name__ == "__main__":
    main()
