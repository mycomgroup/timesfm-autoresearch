# timesfm-autoresearch

AI Agent 自主循环实验系统。目标：找到在 A 股指数分组上泛化最好的预测策略。

**主优化目标：组平均 ROI_Score（`GroupResult.mean_roi_score`）**，而非个股分数。
组平均更稳定，能反映策略的真实泛化能力。

---

## 目录结构

```
timesfm_autoresearch/   ← 实验层
│   experiment.py       ← ★ Agent 唯一可修改的文件
│   evaluate.py         ← 固定：数据加载 + 评估 + 打分
│   log.py              ← 固定：results.tsv / configs.tsv
│   setup.py            ← 固定：环境检查、成分股读取
timesfm_cn_forecast/    ← 基础设施层（只读）
data/
│   market.duckdb       ← A 股行情（daily_data 表）
│   index_market.duckdb ← 指数成分股（index_constituents 表）
results.tsv             ← 实验日志
configs.tsv             ← 每轮超参数快照（自动写入）
```

---

## 核心指标

```
ROI_Score（个股） = 0.7 * ROI + 0.2 * WinRate - 0.1 * (horizon / 5)
                   + 0.05（若 train_source="group"）

GroupScore（主指标）= 组内所有股票 ROI_Score 的均值
```

---

## experiment.py — Agent 唯一可修改的文件

### 超参数

```python
FEATURE_SET   = "basic"    # "basic" | "technical" | "structural" | "full"
CONTEXT_LEN   = 60
TRAIN_DAYS    = 60         # 0 = 全量
HORIZON       = 1          # 1 或 5
TEST_DAYS     = 60
TRAIN_SOURCE  = "single"   # "single" | "group"
TARGET_GROUPS = ["HS300"]  # 可改：["HS300", "ZZ500", "ZZ1000"] 等
SAMPLE_SIZE   = 10         # 每组抽样数，None = 全量
```

### 可修改的函数

- `train_linear_adapter` — 模型本身（Ridge / Lasso / 非线性 / 集成）
- `_fit_adapter` — 特征提取逻辑
- `_train_from_single` / `_train_from_group` — 训练数据组织方式
- `run_experiment` — 整体流程（保持返回 `ExperimentResult`）

### 接口约定（不改签名）

```python
def run_experiment(
    df_target: pd.DataFrame,  # 列：date, value, open, high, low, close, volume
    group: str,
    task_dir: Path,
    group_dfs: Optional[List[pd.DataFrame]] = None,
) -> ExperimentResult: ...
```

---

## 评估 API

```python
from timesfm_autoresearch.evaluate import evaluate_groups, GroupResult
from timesfm_autoresearch.experiment import TARGET_GROUPS, SAMPLE_SIZE

# 主入口：对 TARGET_GROUPS 里的所有组评估，返回按 mean_roi_score 排序的列表
group_results: List[GroupResult] = evaluate_groups(
    groups=TARGET_GROUPS,
    base_task_dir=Path("outputs"),
    sample_size=SAMPLE_SIZE,
    log_path="results.tsv",
    notes="本轮改动说明",
)

# GroupResult 字段
gr.group            # 指数代码
gr.mean_roi_score   # ★ 主指标
gr.median_roi_score
gr.std_roi_score    # 越小越稳定
gr.n_stocks         # 有效股票数
gr.stock_results    # List[StockResult]，个股明细
```

```python
from timesfm_autoresearch.log import init_log, append_result, append_round_separator, write_top_k_csv
from timesfm_autoresearch.setup import get_group_symbols, check_prerequisites
```

---

## 基础设施 API（只读）

### providers.py
```python
from timesfm_cn_forecast.providers import DataRequest, load_historical_data, normalize_symbol
req = DataRequest(provider="duckdb", symbol="sz002594", duckdb_path=MARKET_DUCKDB, kline=True, value_column="close")
df = load_historical_data(req)  # 列：date, value, open, high, low, close, volume
```

### features.py
```python
from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names
# "basic"(5d) | "technical"(15d) | "structural"(15d) | "full"(27d)
feats = FeatureExtractor.compute(context, base_pred, ohlcv_context, feature_names)
```

### backtest.py
```python
from timesfm_cn_forecast.backtest import run_backtest
stats_df = run_backtest(symbol, provider, start_date, end_date,
    context_lengths, horizon, test_days, adapter_path, input_csv, duckdb_path)
# 返回 DataFrame，列：MAE, RMSE, MAPE, HitRate, ContextLen
```

### score.py
```python
from timesfm_cn_forecast.score import calculate_roi_score, calculate_group_score
calculate_group_score(roi_scores)  # → {mean, median, std, min, max, count}
```

### config.py
```python
from timesfm_cn_forecast.config import MARKET_DUCKDB, INDEX_DUCKDB, LOCAL_MODEL_DIR
```

---

## 数据说明

`market.duckdb` — 表 `daily_data`：symbol(VARCHAR), date(DATE), open/high/low/close/volume(DOUBLE)

`index_market.duckdb` — 表 `index_constituents`：index_symbol, code, name
常用指数：`HS300`、`ZZ500`、`ZZ1000`（可查 `index_info` 表）

---

## ⚠️ NEVER STOP

实验循环一旦开始，永不停止，直到用户手动中断。

不允许因为"找到最优"、"已完成总结"、"连续未改善"而停止。
不允许询问用户是否继续。

没有新方向时，继续探索：
- 换 TARGET_GROUPS（ZZ500、ZZ1000）
- 换模型（非线性、集成）
- 换特征工程（log-return、近期加权）
- 调整 TRAIN_SOURCE="group"
- 修改 _fit_adapter 的样本权重策略
