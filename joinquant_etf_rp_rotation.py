# -*- coding: utf-8 -*-
"""
聚宽（JoinQuant）兼容版：跨资产/行业 ETF 波动率目标动量轮动策略 (A1_RP_Top2_VolCap15%)

核心逻辑（与 5 年 Walk-Forward + T+1/T+2/T+3 压力测试完全对齐）：
  1. 标的池：11 只跨资产/宽基/行业 ETF + 1 只国债 ETF (511010.XSHG) 作为避险资产
  2. 周频调仓（每周一开盘执行），信号基于上一交易日收盘数据，绝无未来函数
  3. 排序指标：20 日风险调整动量 = ret_20 / vol_20，选排名前 TOP_K（默认 2，可切 3）
  4. 趋势与波动率风控：
     - 仅当 20 日风险调整动量 > 0 且 收盘价 >= MA60 时配置风险仓位
     - 单标的仓位上限 = min(1/TOP_K, (TARGET_VOL/TOP_K) / 年化20日波动率)
     - 剩余未分配仓位自动泊入国债 ETF (511010.XSHG)
  5. 聚宽兼容规范：使用 builtins.sum、.fillna(0.0).values、.format()（无 f-string / 无 @）
"""

import builtins
import numpy as np
from jqdata import *

# 策略参数
TOP_K = 2
TARGET_VOL = 0.15
MOM_WIN = 20
MA_WIN = 60
MIN_TRADE_DIFF = 0.02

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
    run_weekly(rebalance, weekday=1, time="open")


def _calc_target_weights(context):
    current_data = get_current_data()
    scores = {}
    ann_vols = {}
    above_ma = {}

    for code in RISKY_ETFS:
        if code not in current_data or current_data[code].paused:
            continue
        hist = attribute_history(code, MA_WIN + 5, "1d", ["close"], df=True)
        if hist is None or len(hist) < MA_WIN + 1:
            continue
        closes = hist["close"].fillna(0.0).values
        if closes[-1] <= 0.0 or closes[-1 - MOM_WIN] <= 0.0:
            continue

        rets = np.diff(closes[-(MOM_WIN + 1):]) / closes[-(MOM_WIN + 1):-1]
        vol20 = float(np.std(rets, ddof=1)) + 1e-8
        ret20 = float(closes[-1] / closes[-1 - MOM_WIN] - 1.0)
        ma60 = float(np.mean(closes[-MA_WIN:]))

        scores[code] = ret20 / vol20
        ann_vols[code] = max(vol20 * np.sqrt(252.0), 0.05)
        above_ma[code] = closes[-1] >= ma60

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = ranked[:TOP_K]

    weights = {}
    for code, sc in selected:
        if sc > 0.0 and above_ma.get(code, False):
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


def rebalance(context):
    target_w = _calc_target_weights(context)
    total_val = context.portfolio.total_value
    current_data = get_current_data()

    # 先卖后买释放现金
    for code in list(context.portfolio.positions.keys()):
        if code not in target_w:
            if code in current_data and not current_data[code].paused:
                order_target_value(code, 0.0)

    for code, w in target_w.items():
        if code not in current_data or current_data[code].paused:
            continue
        cur_val = context.portfolio.positions[code].value if code in context.portfolio.positions else 0.0
        cur_w = cur_val / total_val if total_val > 0 else 0.0
        if abs(w - cur_w) >= MIN_TRADE_DIFF:
            order_target_value(code, total_val * w)

    log.info("Rebalance target_weights: {0}".format(target_w))
