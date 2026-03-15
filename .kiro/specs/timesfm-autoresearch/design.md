# Design Document: timesfm-autoresearch

## Overview

将 autoresearch 的"AI agent 自主循环实验"模式迁移到 timesfm-cn-forecast 系统。

**核心类比关系：**

| autoresearch | timesfm-autoresearch |
|---|---|
| `train.py`（Agent 唯一可修改的文件） | `timesfm_autoresearch/experiment.py`（Agent 唯一可修改的文件） |
| `val_bpb`（越低越好） | `ROI_Score`（越高越好） |
| `program.md` | `program.md` |
| `prepare.py`（只读基础设施） | `timesfm_cn_forecast/`（只读基础设施层） |

**关键设计决策**：Agent 不只是调整参数排列组合，而是像 autoresearch 改 `train.py` 一样，直接修改 `experiment.py` 的代码——包括特征工程逻辑、adapter 架构、训练策略、损失函数、正则化方式、context 长度选择策略等。`timesfm_autoresearch/finetuning.py` 也属于 Agent 可修改区（训练逻辑本身就是实验的一部分）。只有 `modeling.py`、`providers.py`、`backtest.py`、`features.py`、`score.py` 等核心推理/数据/评分层是只读基础设施。

核心评分公式：`Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (H / 5)`

---

## Architecture

系统由三层组成：

```
┌─────────────────────────────────────────────────────────┐
│  Agent 指导层                                            │
│  program.md  ←  人类维护，定义实验规则和循环逻辑          │
└─────────────────────────┬───────────────────────────────┘
                          │ Agent 读取并执行
┌─────────────────────────▼───────────────────────────────┐
│  实验层（Agent 修改区）                                   │
│  timesfm_autoresearch/                                   │
│  ├── experiment.py      ← Agent 主要修改的文件            │
│  ├── evaluate.py        ← 固定：运行回测、解析结果         │
│  ├── score.py           ← 固定：ROI_Score 计算            │
│  ├── log.py             ← 固定：results.tsv 读写          │
│  └── setup.py           ← 固定：环境检查                  │
│  timesfm_cn_forecast/                                    │
│  └── finetuning.py      ← Agent 也可修改（训练逻辑）      │
└─────────────────────────┬───────────────────────────────┘
                          │ 调用（只读）
┌─────────────────────────▼───────────────────────────────┐
│  基础设施层（只读，不修改）                               │
│  timesfm_cn_forecast/                                    │
│  ├── features.py        ← FeatureExtractor, FEATURE_SETS │
│  ├── modeling.py        ← AdvancedStockModel, 加载模型    │
│  ├── backtest.py        ← run_backtest, calculate_metrics │
│  └── providers.py       ← load_historical_data, DuckDB   │
│  data/                                                   │
│  ├── market.duckdb      ← A 股行情数据                    │
│  └── index_market.duckdb ← 分组成分股数据                 │
└─────────────────────────────────────────────────────────┘
```

---

## experiment.py — 核心设计

这是整个系统最重要的文件，也是 Agent 唯一可以修改的文件。它的职责是：

1. 定义如何为一只股票训练 adapter（特征工程、训练策略、模型结构）
2. 定义如何评估一只股票（context 长度选择、回测窗口）
3. 暴露统一的 `run_experiment(symbol, group, params)` 接口供 evaluate.py 调用

### 初始基线版本（experiment.py baseline）

```python
# timesfm_autoresearch/experiment.py
# 这是 Agent 唯一可以修改的文件。
# 类比 autoresearch/train.py：修改这里来改变实验策略。
#
# 可以修改的内容：
#   - 特征工程：选择哪些特征、如何组合、是否自定义新特征
#   - Adapter 架构：线性/非线性、正则化、集成方式
#   - 训练策略：train_days、context_len、horizon、损失函数权重
#   - Context 长度选择：固定值 vs 自适应搜索
#   - 数据预处理：归一化方式、异常值处理
#
# 不可以修改的内容（基础设施层，只读）：
#   - timesfm_cn_forecast/modeling.py
#   - timesfm_cn_forecast/backtest.py
#   - timesfm_cn_forecast/providers.py
#   - timesfm_cn_forecast/features.py
#   - data/ 下的数据库文件
#   - timesfm_autoresearch/evaluate.py / score.py / log.py / setup.py
#
# 可以修改的内容（除 experiment.py 外）：
#   - timesfm_cn_forecast/finetuning.py（训练逻辑本身就是实验的一部分）

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from pathlib import Path

from timesfm_cn_forecast.providers import DataRequest, load_historical_data
from timesfm_cn_forecast.finetuning import train_linear_adapter, save_adapter, AdapterWeights
from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names
from timesfm_cn_forecast.modeling import 加载模型, load_advanced_model, 默认模型目录
from timesfm_cn_forecast.backtest import run_backtest, calculate_metrics

# ---------------------------------------------------------------------------
# 超参数（Agent 可直接修改这些常量）
# ---------------------------------------------------------------------------

FEATURE_SET = "basic"       # 特征集: "basic" | "technical" | "structural" | "full"
CONTEXT_LEN = 60            # 训练和推理时的上下文长度
TRAIN_DAYS = 60             # 用于训练 adapter 的历史天数
HORIZON = 1                 # 预测天数: 1 或 5
TEST_DAYS = 20              # 回测评估天数
REGULARIZATION = 0.01       # lstsq rcond 正则化参数

# ---------------------------------------------------------------------------
# 实验接口（evaluate.py 调用这里）
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    symbol: str
    group: str
    win_rate: float     # HitRate / 100，来自回测
    roi: float          # 基于 MAPE 的 ROI 近似：(1 - MAPE/100)
    avg_return: float   # 平均预测收益率
    rmse: float
    horizon: int
    adapter_path: str
    status: str         # "ok" | "failed" | "no_data"


def run_experiment(
    symbol: str,
    group: str,
    task_dir: Path,
    duckdb_path: str = "data/market.duckdb",
) -> ExperimentResult:
    """
    为单只股票运行完整实验：数据加载 → adapter 训练 → 回测评估。
    这是 evaluate.py 调用的唯一入口。
    """
    adapter_path = task_dir / "adapter.pth"
    history_csv = task_dir / "history.csv"

    try:
        # 1. 加载数据
        req = DataRequest(
            symbol=symbol,
            provider="duckdb",
            duckdb_path=duckdb_path,
            kline=True,
            value_column="close",
        )
        df = load_historical_data(req)
        if len(df) < TRAIN_DAYS + CONTEXT_LEN + TEST_DAYS:
            return ExperimentResult(
                symbol=symbol, group=group, win_rate=0.0, roi=0.0,
                avg_return=0.0, rmse=999.0, horizon=HORIZON,
                adapter_path="", status="no_data"
            )
        df.to_csv(history_csv, index=False)

        # 2. 训练 adapter
        _train_adapter(df, adapter_path)

        # 3. 回测评估
        stats_df = run_backtest(
            symbol=symbol,
            provider="local",
            start_date="2015-01-01",
            end_date="2099-01-01",
            context_lengths=[CONTEXT_LEN],
            horizon=HORIZON,
            test_days=TEST_DAYS,
            adapter_path=str(adapter_path),
            input_csv=str(history_csv),
        )

        if stats_df is None or stats_df.empty:
            return ExperimentResult(
                symbol=symbol, group=group, win_rate=0.0, roi=0.0,
                avg_return=0.0, rmse=999.0, horizon=HORIZON,
                adapter_path=str(adapter_path), status="failed"
            )

        best_row = stats_df.loc[stats_df["RMSE"].idxmin()]
        hit_rate = float(best_row["HitRate"])
        mape = float(best_row["MAPE"])
        rmse = float(best_row["RMSE"])

        return ExperimentResult(
            symbol=symbol,
            group=group,
            win_rate=hit_rate / 100.0,
            roi=(1.0 - mape / 100.0),
            avg_return=(1.0 - mape / 100.0) * 100.0,
            rmse=rmse,
            horizon=HORIZON,
            adapter_path=str(adapter_path),
            status="ok",
        )

    except Exception as e:
        return ExperimentResult(
            symbol=symbol, group=group, win_rate=0.0, roi=0.0,
            avg_return=0.0, rmse=999.0, horizon=HORIZON,
            adapter_path="", status=f"failed: {e}"
        )


def _train_adapter(df: pd.DataFrame, adapter_path: Path) -> None:
    """训练并保存 adapter。Agent 可以修改这里的训练逻辑。"""
    prices = df["value"].values
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    ohlcv = df[ohlcv_cols].values if all(c in df.columns for c in ohlcv_cols) else None

    feature_names = get_feature_names(FEATURE_SET)
    n = len(prices) - CONTEXT_LEN - HORIZON + 1
    if n <= 0:
        raise ValueError("数据量不足以生成训练样本")

    samples, targets, base_preds = [], [], []
    for i in range(n):
        context = prices[i: i + CONTEXT_LEN]
        target = prices[i + CONTEXT_LEN + HORIZON - 1]
        base_pred = context[-1]
        ohlcv_ctx = ohlcv[i: i + CONTEXT_LEN] if ohlcv is not None else None
        feats = FeatureExtractor.compute(context, base_pred, ohlcv_ctx, feature_names)
        samples.append(feats)
        targets.append(target)
        base_preds.append(base_pred)

    X = np.nan_to_num(np.array(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array(targets, dtype=np.float32)
    base = np.array(base_preds, dtype=np.float32)

    weights = train_linear_adapter(
        train_X=X, train_y=y, train_base=base,
        context_len=CONTEXT_LEN, horizon_len=HORIZON,
        feature_names=feature_names,
    )
    save_adapter(weights, str(adapter_path))
```

### Agent 可以做的代码级修改示例

这些是 Agent 在实验循环中可以尝试的代码级改动（类比 autoresearch 改 train.py）：

1. **特征工程**：把 `FEATURE_SET = "basic"` 改成 `"full"`，或在 `_train_adapter` 里手动拼接自定义特征
2. **Context 长度自适应**：把固定的 `CONTEXT_LEN = 60` 改成从 `[30, 60, 90, 128]` 中搜索最优值
3. **Adapter 正则化**：修改 `REGULARIZATION` 参数，或在 `_train_adapter` 里换用 Ridge 回归
4. **数据预处理**：在 `_train_adapter` 里加入价格归一化（如 log-return 变换）
5. **训练窗口**：修改 `TRAIN_DAYS`，或改为只用最近 N 天的高波动数据训练
6. **Horizon 切换**：把 `HORIZON = 1` 改成 `5`，观察 ROI_Score 变化
7. **集成策略**：在 `run_experiment` 里训练多个 adapter（不同 context_len），取预测均值

---

## Components and Interfaces

### evaluate.py — 固定评估器

```python
# timesfm_autoresearch/evaluate.py（固定，不修改）
# 实验层固定组件，调用 experiment.py 并计算 ROI_Score

from .experiment import run_experiment, ExperimentResult
from .score import calculate_roi_score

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
    status: str   # "keep" | "eval_failed" | "timeout" | "no_data"
    description: str

def evaluate_stock(
    symbol: str,
    group: str,
    task_dir: Path,
    timeout_seconds: int = 600,
) -> StockResult:
    """
    调用 experiment.run_experiment，计算 ROI_Score，返回 StockResult。
    超时自动标记为 timeout。
    """

def evaluate_group(
    symbols: List[str],
    group: str,
    base_task_dir: Path,
) -> List[StockResult]:
    """对一个 group 内所有股票逐只评估。"""
```

### score.py — 固定评分函数

```python
# timesfm_cn_forecast/score.py（固定，不修改）
# 基础设施层固定组件

def calculate_roi_score(roi: float, win_rate: float, horizon: int) -> float:
    """Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (horizon / 5)"""
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError(f"win_rate 必须在 [0,1]，实际: {win_rate}")
    if horizon not in {1, 5}:
        raise ValueError(f"horizon 必须在 {{1,5}}，实际: {horizon}")
    return round(0.7 * roi + 0.2 * win_rate - 0.1 * (horizon / 5), 4)
```

### log.py — 固定日志管理

```python
# timesfm_autoresearch/log.py（固定，不修改）

HEADER = "timestamp\tsymbol\tgroup\thorizon\troi\twin_rate\troi_score\trmse\tstatus\tdescription"

def init_log(log_path: str) -> None: ...
def append_result(log_path: str, result: StockResult, timestamp: str) -> None: ...
def append_round_separator(log_path: str, round_num: int, best_roi_score: float) -> None: ...
def write_top_k_csv(results: List[StockResult], output_path: str, k: int = 10) -> None: ...
def print_top_k_table(results: List[StockResult], k: int = 10) -> None: ...
```

### setup.py — 固定环境检查

```python
# timesfm_autoresearch/setup.py（固定，不修改）

REQUIRED_FILES = [
    "data/market.duckdb",
    "data/index_market.duckdb",
    "timesfm_autoresearch/experiment.py",
]

def check_prerequisites(base_dir: str = ".") -> List[str]:
    """返回所有缺失项列表，空列表表示全部就绪。"""

def get_group_symbols(group: str, index_duckdb: str, min_days: int = 200) -> List[str]:
    """从 index_market.duckdb 读取分组成分股，过滤数据不足的股票。"""
```

---

## 实验循环流程

```
program.md 指导 Agent 执行以下循环：

SETUP:
  1. 检查前置条件（check_prerequisites）
  2. 确认 run_tag，初始化 results.tsv
  3. 读取 experiment.py 作为基线

LOOP FOREVER:
  1. 选择候选 Group（Fast_Track：3组×5只快速筛）
  2. 对候选 Group 内股票逐只调用 evaluate_stock()
  3. 计算 ROI_Score，写入 results.tsv
  4. 输出 Top-K CSV
  5. 分析结果：本轮最优 ROI_Score vs 历史最优
  6. 如果改善 → 保留当前 experiment.py，在此基础上继续探索
     如果未改善 → git reset experiment.py 到历史最优版本，换方向
  7. 修改 experiment.py（代码级改动，不只是参数）
  8. git commit experiment.py
  9. 回到步骤 1
```

---

## 数据模型

### results.tsv

```
timestamp	symbol	group	horizon	roi	win_rate	roi_score	rmse	status	description
20260601_083000	002594	SW_Battery	1	0.023	0.65	0.146	1.85	keep	baseline: basic features, context=60
20260601_090000	---ROUND_END---	-	-	-	-	0.146	-	-	Round 1 ended, best=0.146
```

### top_k_\<timestamp\>.csv

```
rank,symbol,group,roi_score,roi,win_rate,horizon,avg_return,rmse
1,002594,SW_Battery,0.1463,0.023,0.65,1,2.3,1.85
```

---

## Correctness Properties

### Property 1: Score_Calculator 公式正确性

*For any* `roi`（任意实数）、`win_rate`（∈ [0,1]）、`horizon`（∈ {1,5}），`calculate_roi_score` 返回值等于 `round(0.7*roi + 0.2*win_rate - 0.1*(horizon/5), 4)`，且幂等。

### Property 2: Score_Calculator 输入校验

*For any* `win_rate` ∉ [0,1] 或 `horizon` ∉ {1,5}，`calculate_roi_score` 抛出 `ValueError`。

### Property 3: Top-K 排序正确性

*For any* 股票结果列表，`write_top_k_csv` 输出的 CSV 中，所有行按 `roi_score` 降序排列，且只包含 `status="keep"` 的股票。

### Property 4: Top-K min_roi_score 过滤

*For any* 结果列表和阈值 `min_roi_score`，输出中所有股票的 `roi_score ≥ min_roi_score`。

### Property 5: 前置条件检查完整性

*For any* 文件系统状态，`check_prerequisites` 返回所有缺失项，且当全部就绪时返回空列表。

### Property 6: ExperimentResult 状态完整性

*For any* 调用 `run_experiment` 的结果，`status` 字段必须是 `"ok"` | `"failed"` | `"no_data"` 之一，且当 `status != "ok"` 时 `roi_score` 计算结果为 0.0。

---

## Error Handling

| 场景 | 处理方式 |
|---|---|
| 数据不足（< TRAIN_DAYS + CONTEXT_LEN + TEST_DAYS） | status="no_data"，roi_score=0 |
| run_experiment 抛出异常 | status="failed: {msg}"，roi_score=0 |
| evaluate_stock 超时（>10分钟） | status="timeout"，roi_score=0 |
| win_rate 不在 [0,1] | calculate_roi_score 抛出 ValueError |
| horizon 不在 {1,5} | calculate_roi_score 抛出 ValueError |
| 前置条件不满足 | check_prerequisites 返回缺失列表，Agent 打印并终止 |
| experiment.py 语法错误 | Agent 捕获 ImportError，git reset 到上一版本 |

---

## 目录结构

```
autoresearch/                    ← 工作目录（本 workspace）
├── program.md                   ← Agent 指导文件（人类维护）
│
├── timesfm_autoresearch/        ← 实验层（Agent 修改区）
│   ├── __init__.py
│   ├── experiment.py            ← Agent 唯一可修改的文件（类比 train.py）
│   ├── finetuning.py            ← Agent 也可修改（训练逻辑是实验的一部分）
│   ├── evaluate.py              ← 固定：调用 experiment，计算 ROI_Score
│   ├── log.py                   ← 固定：results.tsv / top_k CSV
│   └── setup.py                 ← 固定：环境检查、分组成分股读取
│
├── timesfm_cn_forecast/         ← 基础设施层（只读，不修改，类比 prepare.py）
│   ├── score.py                 ← 固定：ROI_Score 评分公式
│   ├── features.py
│   ├── modeling.py
│   ├── backtest.py
│   ├── providers.py
│   └── universe/
│
├── data/
│   ├── market.duckdb
│   └── index_market.duckdb
│
├── tests/
│   └── test_timesfm_autoresearch/
│       ├── test_score.py
│       ├── test_log.py
│       └── test_setup.py
│
└── results.tsv                  ← 实验日志（不 git 追踪）
```

---

## Testing Strategy

单元测试 + 属性测试（hypothesis），测试文件位于 `tests/test_timesfm_autoresearch/`。

- `test_score.py`：Property 1、2（公式正确性、输入校验）
- `test_log.py`：Property 3、4（Top-K 排序、min_roi_score 过滤）
- `test_setup.py`：Property 5（前置条件检查完整性）
- `test_evaluate.py`：Property 6（ExperimentResult 状态完整性，用 mock 替代真实模型调用）
