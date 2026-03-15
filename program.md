# timesfm-autoresearch

AI Agent 自主循环实验系统。类比 autoresearch/train.py 模式：Agent 修改 `experiment.py`，
用 ROI_Score 衡量效果，循环迭代找到最优预测策略。

---

## 目录结构

```
autoresearch/
├── program.md                        ← 本文件，Agent 指导手册
├── timesfm_autoresearch/             ← 实验层（Agent 修改区）
│   ├── experiment.py                 ← ★ Agent 唯一可修改的文件
│   ├── evaluate.py                   ← 固定：数据加载 + 调用 experiment + 打分
│   ├── log.py                        ← 固定：results.tsv / top_k CSV
│   └── setup.py                      ← 固定：环境检查、成分股读取
├── timesfm_cn_forecast/              ← 基础设施层（只读，不修改）
│   ├── providers.py                  ← 数据加载
│   ├── features.py                   ← 特征工程
│   ├── modeling.py                   ← TimesFM 模型加载
│   ├── backtest.py                   ← 滚动回测
│   └── score.py                      ← ROI_Score 公式
├── data/
│   ├── market.duckdb                 ← A 股行情（daily_data 表）
│   └── index_market.duckdb          ← 指数成分股（index_constituents 表）
└── results.tsv                       ← 实验日志（不 git 追踪）
```

---

## 核心指标

```
ROI_Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (horizon / 5)
            + 0.05  （若 train_source="group"）
```

目标：**ROI_Score 越高越好**。

---

## Setup

1. 创建实验分支：`git checkout -b autoresearch/<tag>`（tag 用日期，如 `mar15`）
2. 检查前置条件：
   ```python
   from timesfm_autoresearch.setup import check_prerequisites
   missing = check_prerequisites(".")
   # 空列表 = 就绪
   ```
3. 初始化日志：
   ```python
   from timesfm_autoresearch.log import init_log
   init_log("results.tsv")
   ```
4. 读取 `experiment.py` 作为基线，确认可以跑通一只股票。

---

## 可修改的文件

### `timesfm_autoresearch/experiment.py` ★ 主战场

这是 Agent **唯一可以修改**的文件。所有实验策略都在这里。

**可修改的超参数（顶部常量）：**

```python
FEATURE_SET  = "basic"   # "basic" | "technical" | "structural" | "full"
CONTEXT_LEN  = 60        # 训练和推理时的上下文长度
TRAIN_DAYS   = 60        # 用于训练 adapter 的历史天数（0 = 全量）
HORIZON      = 1         # 预测天数：1 或 5
TEST_DAYS    = 20        # 回测评估天数
TRAIN_SOURCE = "single"  # "single"（目标股票自身）| "group"（分组联合训练）
```

**可修改的函数：**

- `train_linear_adapter(X, y, base, feature_names, stock_code)` — 模型本身，可换 Ridge/非线性/集成
- `_fit_adapter(frames, adapter_path, stock_code)` — 特征提取 + 调用训练
- `_train_from_single(df, adapter_path)` — single 模式训练逻辑
- `_train_from_group(group_dfs, adapter_path)` — group 模式训练逻辑
- `run_experiment(df_target, group, task_dir, group_dfs)` — 整体流程（保持返回 `ExperimentResult`）

**接口约定（不要改签名）：**

```python
def run_experiment(
    df_target: pd.DataFrame,   # 目标股票数据，由 evaluate.py 传入，不需要自己加载
    group: str,
    task_dir: Path,
    group_dfs: Optional[List[pd.DataFrame]] = None,  # TRAIN_SOURCE="group" 时有值
) -> ExperimentResult: ...
```

`df_target` 已经是干净的 DataFrame，列：`date, value, open, high, low, close, volume`。
`df_target.attrs["symbol"]` 是股票代码。

**代码级改动示例：**

```python
# 1. 换特征集
FEATURE_SET = "full"

# 2. 切换 group 训练
TRAIN_SOURCE = "group"

# 3. 换正则化（在 train_linear_adapter 里）
coef, *_ = np.linalg.lstsq(X_aug, residuals, rcond=0.001)

# 4. 换成 Ridge 回归
from sklearn.linear_model import Ridge
model = Ridge(alpha=1.0).fit(X_scaled, residuals)
coef = np.append(model.coef_, model.intercept_).astype(np.float32)

# 5. log-return 归一化
prices = np.log(df["value"].values + 1e-8)

# 6. 自适应 context 长度（在 run_experiment 里搜索）
for clen in [30, 60, 90, 128]:
    ...
```

---

## 不可修改的文件

### `timesfm_cn_forecast/` 全部文件

这是只读基础设施层。

---

## 基础设施 API 参考

### `timesfm_cn_forecast/providers.py`

```python
from timesfm_cn_forecast.providers import DataRequest, load_historical_data, normalize_symbol

# 从 DuckDB 加载单只股票（含 K 线）
req = DataRequest(
    provider="duckdb",
    symbol="sz002594",       # 带前缀，或裸代码（自动归一化）
    duckdb_path="data/market.duckdb",
    kline=True,              # True = 返回 open/high/low/close/volume
    value_column="close",    # 作为 df["value"] 的来源列
    start="2020-01-01",      # 可选，过滤起始日期
    end="2026-01-01",        # 可选，过滤结束日期
)
df = load_historical_data(req)
# 返回 DataFrame，列：date, value, open, high, low, close, volume

# 从本地 CSV 加载
req = DataRequest(
    provider="local",
    input_csv="path/to/history.csv",
    kline=True,
    value_column="close",
)
df = load_historical_data(req)

# 代码归一化（裸代码 → 带前缀）
sym = normalize_symbol("002594", "duckdb")  # → "sz002594"
sym = normalize_symbol("600519", "duckdb")  # → "sh600519"
```

### `timesfm_cn_forecast/features.py`

```python
from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names, FEATURE_SETS

# 可用特征集
# "basic":      5 维  — base_pred, last_price, mean_price, pct_change, volatility
# "technical":  15 维 — basic + MACD, RSI, Bollinger, OHLCV
# "structural": 15 维 — basic + K线形态（实体、影线、缺口等）
# "full":       27 维 — 全部特征

feature_names = get_feature_names("technical")  # → List[str]

# 计算特征向量（numpy array）
feats = FeatureExtractor.compute(
    context,          # np.ndarray，价格序列（长度 = CONTEXT_LEN）
    base_pred,        # float，基础预测值（通常用 context[-1]）
    ohlcv_context,    # np.ndarray shape (CONTEXT_LEN, 5) 或 None
    feature_names,    # List[str]，指定要哪些特征
)
# 返回 np.ndarray，shape = (len(feature_names),)
```

### `timesfm_cn_forecast/backtest.py`

```python
from timesfm_cn_forecast.backtest import run_backtest, calculate_metrics

# 滚动回测（返回 DataFrame）
stats_df = run_backtest(
    symbol="sz002594",
    provider="local",            # "local" 或 "duckdb"
    start_date="2000-01-01",
    end_date="2099-01-01",
    context_lengths=[60],        # 测试哪些 context 长度
    horizon=1,                   # 预测步长
    test_days=20,                # 回测最后 N 天
    adapter_path="adapter.pth",  # 可选，有则用 AdvancedStockModel
    input_csv="history.csv",     # provider="local" 时必填
    duckdb_path=None,            # provider="duckdb" 时必填
)
# 返回 DataFrame，列：MAE, RMSE, MAPE, HitRate, ContextLen

# 单独计算指标
metrics = calculate_metrics(y_true, y_pred)
# 返回 dict：{"MAE": float, "RMSE": float, "MAPE": float, "HitRate": float}
```

### `timesfm_cn_forecast/score.py`

```python
from timesfm_cn_forecast.score import calculate_roi_score

score = calculate_roi_score(
    roi=0.05,           # 回测 ROI（任意实数）
    win_rate=0.6,       # 胜率，必须在 [0, 1]
    horizon=1,          # 预测天数，必须是 1 或 5
    train_source="single",  # "single" 或 "group"（group 额外 +0.05）
)
# 返回 float，保留 4 位小数
```

### `timesfm_autoresearch/evaluate.py`（固定，不修改）

```python
from timesfm_autoresearch.evaluate import evaluate_stock, evaluate_group, StockResult

# 评估单只股票（自动加载数据 + 超时保护）
result: StockResult = evaluate_stock(
    symbol="sz002594",
    group="HS300",
    task_dir=Path("outputs/HS300/sz002594"),
    group_symbols=None,       # TRAIN_SOURCE="group" 时传入分组股票列表
    timeout_seconds=600,
)
# StockResult 字段：
#   symbol, group, roi_score, roi, win_rate, horizon,
#   avg_return, rmse, status, description
# status: "keep" | "eval_failed" | "timeout" | "no_data"

# 评估整个分组（自动快照当前 experiment.py 配置到 configs.tsv）
results: List[StockResult] = evaluate_group(
    symbols=["sz002594", "sh600519"],
    group="HS300",
    base_task_dir=Path("outputs"),
    log_path="results.tsv",        # configs.tsv 写到同目录
    notes="尝试 Ridge alpha=0.2",  # 可选，描述本轮改动
    group_symbols=None,
)
```

注意：数据加载在 evaluate.py 内部完成，experiment.py 不需要也不应该自己加载数据。

### `timesfm_autoresearch/log.py`（固定，不修改）

```python
from timesfm_autoresearch.log import (
    init_log, append_result, append_round_separator,
    append_round_config, write_top_k_csv, print_top_k_table
)

init_log("results.tsv")                          # 创建 results.tsv + configs.tsv（已存在则跳过）
append_result("results.tsv", result)             # 追加一条 StockResult
append_round_separator("results.tsv", round_num=1, best_roi_score=0.88)

# ★ 每轮开始前记录本轮配置（便于追溯探索历史）
append_round_config(
    "results.tsv",
    round_num=1,
    config={
        "FEATURE_SET": "basic",
        "CONTEXT_LEN": 60,
        "TRAIN_DAYS": 60,
        "HORIZON": 1,
        "TEST_DAYS": 60,
        "TRAIN_SOURCE": "single",
        "model": "Ridge(alpha=0.1)",
    },
    notes="尝试 Ridge alpha=0.2，对比上轮 0.1",
)
# 写入 configs.tsv（与 results.tsv 同目录），列：timestamp, round_num, config_json, notes

write_top_k_csv(results, "top10.csv", k=10, min_roi_score=0.0)
print_top_k_table(results, k=10)
```

### `timesfm_autoresearch/setup.py`（固定，不修改）

```python
from timesfm_autoresearch.setup import check_prerequisites, get_group_symbols

# 检查前置条件（返回缺失文件列表，空 = 就绪）
missing = check_prerequisites()

# 读取指数成分股（自动过滤数据不足的股票）
symbols = get_group_symbols(
    group="HS300",    # 指数代码（见 index_info 表）
    min_days=200,     # 最少交易日数
)
# 返回带前缀的股票代码列表，如 ["sz002594", "sh600519", ...]
```

---

## 实验循环

```
SETUP:
  1. check_prerequisites(".")  → 确认就绪
  2. git checkout -b autoresearch/<tag>（如已在实验分支则跳过）
  3. init_log("results.tsv")
  4. 读取 experiment.py 作为基线

LOOP FOREVER:
  1. 选择候选 Group（建议 Fast Track：3 组 × 5 只快速筛）
     symbols = get_group_symbols("HS300", ...)[:5]

  2. 逐只评估（自动记录本轮配置到 configs.tsv）
     results = evaluate_group(
         symbols, group,
         base_task_dir=Path("outputs"),
         log_path="results.tsv",
         notes="本轮改动说明，如：尝试 Ridge alpha=0.2",
     )

  3. 记录结果
     for r in results:
         append_result("results.tsv", r)
     write_top_k_csv(results, f"top10_{timestamp}.csv")
     print_top_k_table(results)

  4. 分析：本轮最优 ROI_Score vs 历史最优
     best = max(r.roi_score for r in results if r.status == "keep")

  5. 如果改善 → git commit experiment.py，在此基础上继续探索
     如果未改善 → git checkout experiment.py（回滚），换方向

  6. 修改 experiment.py（代码级改动）

  7. 回到步骤 1，永不停止
```

---

## ⚠️ NEVER STOP — 强制循环规则

**实验循环一旦开始，绝对不能停下来。** 以下情况均不允许停止：

- 不允许因为"已完成总结"而停止
- 不允许因为"找到最优配置"而停止
- 不允许因为"连续多轮未改善"而停止
- 不允许询问用户"是否继续"
- 不允许输出"实验循环持续运行中..."之类的结束语后停止

**如果感觉没有新方向，必须继续探索：**
- 尝试组合之前的近优方案（如 Ridge alpha=0.1 + 不同 CONTEXT_LEN）
- 尝试更激进的改动（非线性模型、集成多个 adapter）
- 换一个 Group（ZZ500、ZZ1000 等）重新评估
- 调整 HORIZON（1 → 5）观察变化
- 修改 `_fit_adapter` 里的样本权重（近期数据加权）
- 尝试 log-return 归一化

**用户可能在睡觉。你是完全自主的研究员。循环永不结束，直到用户手动中断你。**

---

## 规则

**可以做：**
- 修改 `experiment.py` 的任何内容：超参数、特征工程、训练策略、数据预处理、模型结构
- 切换 `TRAIN_SOURCE = "group"`（evaluate.py 会自动传入 `group_dfs`）

**不可以做：**
- 修改 `timesfm_cn_forecast/` 下的任何文件
- 修改 `evaluate.py`、`log.py`、`setup.py`
- 修改 `data/` 下的数据库文件
- 在 `experiment.py` 里自己加载数据（数据由 evaluate.py 传入）
- 安装新的 Python 包（只能用 `pyproject.toml` 已有的依赖）

**简洁原则**：同等效果下，代码越简单越好。删代码得到相同结果 = 胜利。

---

## 数据说明

`data/market.duckdb` — 表 `daily_data`：

| 列 | 类型 | 说明 |
|---|---|---|
| symbol | VARCHAR | 带前缀，如 `sz002594`、`sh600519` |
| date | DATE | 交易日 |
| open/high/low/close | DOUBLE | 复权价格 |
| volume | DOUBLE | 成交量 |

`data/index_market.duckdb` — 表 `index_constituents`：

| 列 | 类型 | 说明 |
|---|---|---|
| index_symbol | VARCHAR | 指数代码，如 `HS300` |
| code | VARCHAR | 裸股票代码，如 `002594` |
| name | VARCHAR | 股票名称 |

常用指数代码：`HS300`（沪深300）、`ZZ500`（中证500）等，可查 `index_info` 表。
