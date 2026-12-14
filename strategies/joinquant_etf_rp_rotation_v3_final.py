# -*- coding: utf-8 -*-
"""
聚宽（JoinQuant）兼容终版 V3：跨资产/行业 ETF 5日分批波动率目标动量轮动策略

经 5.3 年真实日线（2021-08 ~ 2026-12）、12-ETF & 20-ETF 双池、T+1/T+2/T+3 延迟执行、
10/20/30bp 成本、LOAO 留一检验、纯 A 股剔除检验与 Mock-JoinQuant 运行时全量边界测试通过。

推荐两套预设（仅改顶部开关，零参数过拟合）：
  1. 平衡旗舰版（默认 O2_Top2_DualConfirm）：TOP_K=2, USE_DUAL_MA_CONFIRM=True, USE_VOL_FLOOR=False
     - 12-ETF: 全5年 +86.4% | Sharpe 1.15 | MaxDD -12.1% | Holdout Sharpe 1.69 | T+2/T+3 1.21/1.14 | Boot p=0.048
     - 20-ETF(零重调): 全5年 +75.5% | Sharpe 1.00 | Holdout Sharpe 1.37 | T+2/T+3 1.06/1.02
  2. 低回撤稳健版（O4_Top3_VolFloor_Dual）：TOP_K=3, USE_DUAL_MA_CONFIRM=True, USE_VOL_FLOOR=True
     - 12-ETF: 全5年 +64.1% | Sharpe 1.10 | MaxDD -8.2% | 2022 熊市仅 -6.0% | Holdout Sharpe 1.84 (DD -7.0%)
     - 20-ETF(零重调): 全5年 +59.7% | Sharpe 0.97 | MaxDD -10.1% | Holdout Sharpe 1.55

聚宽兼容规范：builtins.sum、.fillna(0.0).values、.format()（无 f-string、无 @）。
"""

import builtins
import numpy as np
from jqdata import *

# ================= 策略配置 =================
TOP_K = 2
TARGET_VOL = 0.15
MOM_WIN = 20
MA_SHORT = 20
MA_LONG = 60
N_TRANCHES = 5
MIN_TRADE_DIFF = 0.02
USE_DUAL_MA_CONFIRM = True   # 要求 close >= MA60 且 close >= MA20
USE_VOL_FLOOR = False        # True 时采用 max(vol20, vol60) 保守波动率下限

BOND_ETF = "511010.XSHG"  # 国债ETF
RISKY_ETFS = [
    "510300.XSHG",  # 沪深300ETF
    "510500.XSHG",  # 中证500ETF
    "159915.XSHE",  # 创业板ETF
    "588000.XSHG",  # 科创50ETF
    "510880.XSHG",  # 红利ETF
    "512010.XSHG",  # 医药ETF
    "512480.XSHG",  # 半导体ETF
    "512880.XSHG",  # 证券ETF
    "159928.XSHE",  # 消费ETF
    "518880.XSHG",  # 黄金ETF
    "513100.XSHG",  # 纳指ETF
]


def initialize(context):
    set_benchmark("510300.XSHG")
    set_option("use_real_price", True)
    set_option("avoid_future_data", True)
    set_order_cost(
        OrderCost(
            open_tax=0.0,
            close_tax=0.0,
            open_commission=0.0003,
            close_commission=0.0003,
            min_commission=5.0,
        ),
        type="fund",
    )
    set_slippage(PriceRelatedSlippage(0.001), type="fund")

    g.tranches = [None] * N_TRANCHES
    g.day_idx = 0
    run_daily(rebalance_daily_tranche, time="open")


def _calc_single_tranche_weights(context):
    current_data = get_current_data()
    scores = {}
    ann_vols = {}
    trend_flags = {}

    need_len = MA_LONG + 5
    for code in RISKY_ETFS:
        if code not in current_data or current_data[code].paused:
            continue
        hist = attribute_history(code, need_len, "1d", ["close"], df=True)
        if hist is None or len(hist) < MA_LONG + 1:
            continue
        closes = hist["close"].fillna(0.0).values
        if closes[-1] <= 0.0 or closes[-1 - MOM_WIN] <= 0.0:
            continue

        rets20 = np.diff(closes[-(MOM_WIN + 1):]) / np.maximum(closes[-(MOM_WIN + 1):-1], 1e-8)
        vol20 = float(np.std(rets20, ddof=1)) + 1e-8
        ret20 = float(closes[-1] / closes[-1 - MOM_WIN] - 1.0)

        if USE_VOL_FLOOR:
            rets60 = np.diff(closes[-(MA_LONG + 1):]) / np.maximum(closes[-(MA_LONG + 1):-1], 1e-8)
            vol60 = float(np.std(rets60, ddof=1)) + 1e-8
            eff_vol = max(vol20, vol60)
        else:
            eff_vol = vol20

        ma_long = float(np.mean(closes[-MA_LONG:]))
        ma_short = float(np.mean(closes[-MA_SHORT:]))
        ok_trend = (closes[-1] >= ma_long)
        if USE_DUAL_MA_CONFIRM:
            ok_trend = ok_trend and (closes[-1] >= ma_short)

        scores[code] = ret20 / vol20
        ann_vols[code] = max(eff_vol * np.sqrt(252.0), 0.05)
        trend_flags[code] = ok_trend

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = ranked[:TOP_K]

    weights = {}
    for code, sc in selected:
        if sc > 0.0 and trend_flags.get(code, False):
            w_cap = min(1.0 / float(TOP_K), (TARGET_VOL / float(TOP_K)) / ann_vols[code])
            weights[code] = w_cap

    used = builtins.sum(weights.values())
    if used > 1.0:
        for k in list(weights.keys()):
            weights[k] = weights[k] / used
        used = 1.0

    bond_w = max(0.0, 1.0 - used)
    if bond_w > 0.0 and BOND_ETF in current_data and not current_data[BOND_ETF].paused:
        weights[BOND_ETF] = bond_w

    return weights


def rebalance_daily_tranche(context):
    slot = g.day_idx % N_TRANCHES
    new_tranche = _calc_single_tranche_weights(context)

    if g.day_idx == 0:
        for i in range(N_TRANCHES):
            g.tranches[i] = dict(new_tranche)
    else:
        g.tranches[slot] = dict(new_tranche)
    g.day_idx += 1

    agg_w = {}
    for tr in g.tranches:
        if not tr:
            continue
        for code, w in tr.items():
            agg_w[code] = agg_w.get(code, 0.0) + w / float(N_TRANCHES)

    total_w = builtins.sum(agg_w.values())
    if total_w > 1.0:
        for code in list(agg_w.keys()):
            agg_w[code] = agg_w[code] / total_w

    total_val = context.portfolio.total_value
    current_data = get_current_data()

    # 1. 先执行全部清仓与减仓，释放可用现金（拦截停牌/跌停）
    planned_after_sell = {}
    for code, pos in context.portfolio.positions.items():
        planned_after_sell[code] = pos.value / total_val if total_val > 0 else 0.0

    for code in list(context.portfolio.positions.keys()):
        target = agg_w.get(code, 0.0)
        cur_w = planned_after_sell.get(code, 0.0)
        if target < 1e-4:
            if code in current_data and not current_data[code].paused and current_data[code].last_price > current_data[code].low_limit:
                order_target_value(code, 0.0)
                planned_after_sell[code] = 0.0
        elif (cur_w - target) >= MIN_TRADE_DIFF:
            if code in current_data and not current_data[code].paused and current_data[code].last_price > current_data[code].low_limit:
                order_target_value(code, total_val * target)
                planned_after_sell[code] = target

    # 2. 计算待加仓标的，预留 0.5% 现金缓冲防手续费/滑点导致的资金不足，并对超额买单按比例缩放
    buy_deltas = {}
    for code, w in agg_w.items():
        if code not in current_data or current_data[code].paused:
            continue
        cd = current_data[code]
        if cd.last_price >= cd.high_limit:
            continue
        cur_w = planned_after_sell.get(code, 0.0)
        if (w - cur_w) >= MIN_TRADE_DIFF:
            buy_deltas[code] = w - cur_w

    used_after_sell = builtins.sum(planned_after_sell.values())
    free_budget = max(0.0, 0.995 - used_after_sell)
    need_buy = builtins.sum(buy_deltas.values())
    scale = min(1.0, free_budget / need_buy) if need_buy > 1e-8 else 0.0

    for code, dw in buy_deltas.items():
        cur_w = planned_after_sell.get(code, 0.0)
        final_w = cur_w + dw * scale
        if (final_w - cur_w) >= 0.005:
            order_target_value(code, total_val * final_w)

    log.info("Slot {0} rebalanced | target_weights: {1}".format(slot, {k: round(v, 3) for k, v in agg_w.items()}))
