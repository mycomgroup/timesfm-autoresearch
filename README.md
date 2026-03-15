# autoresearch × TimesFM A股预测

基于 [autoresearch](https://github.com/karpathy/autoresearch) 的思路，把 AI Agent 自主循环实验模式迁移到 A 股量化预测场景。

Agent 修改 `experiment.py`，用 ROI_Score 衡量效果，循环迭代找到最优预测策略。

---

## 快速开始

**环境要求：** Python 3.10+，[uv](https://docs.astral.sh/uv/)，macOS / Linux

```bash
# 1. 安装依赖
uv sync

# 2. 检查前置条件
uv run python -c "
from timesfm_autoresearch.setup import check_prerequisites
missing = check_prerequisites()
print('缺失:', missing if missing else '全部就绪')
"
```

---

## 运行方式

### 零样本基线（不训练 adapter，直接用原始 TimesFM）

```bash
uv run python -m timesfm_autoresearch.run_group_baseline \
  --group HS300 \
  --sample-size 10 \
  --context-len 60 \
  --horizon 1 \
  --test-days 20
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--group` | 必填 | 指数代码，如 `HS300`、`ZZ500` |
| `--sample-size` | 10 | 随机抽样股票数 |
| `--context-len` | 60 | 上下文长度 |
| `--horizon` | 1 | 预测步长（1 或 5） |
| `--test-days` | 20 | 回测天数 |
| `--min-days` | 200 | 最少历史天数过滤 |
| `--output-dir` | `outputs/baseline` | 结果输出目录 |
| `--log` | `results.tsv` | 日志文件 |

### 实验评估（训练 adapter + 回测，走 experiment.py 策略）

```bash
uv run python -m timesfm_autoresearch.run_group_eval \
  --group HS300 \
  --sample-size 10 \
  --round 1
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--group` | 必填 | 指数代码 |
| `--sample-size` | 全量 | 随机抽样股票数 |
| `--round` | 1 | 实验轮次编号（写入日志） |
| `--min-days` | 200 | 最少历史天数过滤 |
| `--timeout` | 600 | 单只股票超时秒数 |
| `--output-dir` | `outputs/eval` | 结果输出目录 |
| `--log` | `results.tsv` | 日志文件 |

---

## 查看可用指数

```bash
uv run python -c "
import duckdb
con = duckdb.connect('data/index_market.duckdb', read_only=True)
print(con.execute('SELECT index_symbol, COUNT(*) as n FROM index_constituents GROUP BY index_symbol ORDER BY n DESC').fetchdf().to_string(index=False))
con.close()
"
```

---

## 项目结构

```
timesfm_autoresearch/        ← 实验层（Agent 修改区）
  experiment.py              ← ★ Agent 唯一可修改的文件
  evaluate.py                ← 固定：数据加载 + 调用 experiment + 打分
  log.py                     ← 固定：results.tsv / top_k CSV
  setup.py                   ← 固定：环境检查、成分股读取
  run_group_baseline.py      ← 零样本基线脚本
  run_group_eval.py          ← 实验评估脚本

timesfm_cn_forecast/         ← 基础设施层（只读，不修改）
  config.py                  ← 数据路径配置
  providers.py               ← 数据加载（DuckDB / CSV）
  features.py                ← 特征工程
  modeling.py                ← TimesFM 模型加载 + LinearAdapter
  backtest.py                ← 滚动回测
  score.py                   ← ROI_Score 公式

data/
  market.duckdb              ← A 股行情（daily_data 表）
  index_market.duckdb        ← 指数成分股（index_constituents 表）

local_timesfm_model/         ← TimesFM 2.5 本地权重
program.md                   ← Agent 指导手册（含完整 API 参考）
results.tsv                  ← 实验日志（不 git 追踪）
```

---

## 核心指标

```
ROI_Score = 0.7 × ROI + 0.2 × WinRate - 0.1 × (horizon / 5)
            + 0.05  （若使用 group 联合训练）
```

ROI_Score 越高越好。

---

## Agent 实验循环

详见 `program.md`。核心流程：

1. 读 `experiment.py` 作为基线
2. 跑 `run_group_eval` 评估 ROI_Score
3. 如果改善 → `git commit experiment.py`，继续探索
4. 如果未改善 → `git checkout experiment.py`，换方向
5. 修改 `experiment.py`（特征、训练策略、模型结构）
6. 回到步骤 2，循环不止

---

## License

MIT
