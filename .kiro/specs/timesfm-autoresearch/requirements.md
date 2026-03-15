# Requirements Document

## Introduction

将 autoresearch 的"AI agent 自主循环实验"模式迁移到 timesfm-cn-forecast 系统，
让 Agent 自动执行 fast_1d_roi_design.md 定义的 A 股选股流程：
筛组 → 单股评估 → 输出 Top-K，并能自主调整参数（horizon、feature_set、train_days 等）
迭代优化 ROI Score，overnight 无人值守运行。

核心评分函数（ROI 优先）：
  Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (H / 5)

类比 autoresearch：
- `train.py`  → `run_single_stock_eval.sh`（Agent 调用的执行单元）
- `val_bpb`   → ROI Score（优化目标，越高越好）
- `program.md`→ 本 spec 衍生的 `program.md`（指导 Agent 行为的 Markdown 文件）

---

## Glossary

- **Agent**：执行自主实验循环的 AI（如 Claude/Codex），读取 program.md 后自主运行。
- **ROI_Score**：核心评分，Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (H / 5)，越高越好。
- **ROI**：单笔投入 100 的平均盈利 / 100，基于回测 test_days 内的预测信号。
- **WinRate**：回测期内正收益次数 / 总交易次数。
- **Horizon**：预测天数，取值 1 或 5。
- **Feature_Set**：特征集，取值 `basic` 或 `full`。
- **Train_Days**：适配器训练窗口天数，默认 60。
- **Test_Days**：回测评估窗口天数，默认 20。
- **Group**：A 股分组，如 `SW_Battery`、`SW_Semiconductor`、`SW_Bank`。
- **Fast_Track**：极速筛组阶段，每组只抽 5 只股票，只跑 3 个代表组。
- **Single_Stock_Eval**：单股精评阶段，对候选股票逐只运行完整回测。
- **Top_K**：最终输出的 ROI_Score 最高的 K 只股票推荐列表。
- **Experiment_Log**：记录每次实验参数与结果的 TSV 文件（`results.tsv`）。
- **program.md**：指导 Agent 行为的 Markdown 文件，类比 autoresearch/program.md。
- **Eval_Log**：单股评估产出的 `eval.log`，包含 ROI、WinRate、RMSE 等指标。
- **ROI_Parser**：从 Eval_Log 中提取 ROI、WinRate、AvgReturn 的解析模块。
- **Score_Calculator**：根据 ROI、WinRate、Horizon 计算 ROI_Score 的模块。

---

## Requirements

### Requirement 1：program.md 指导文件

**User Story:** 作为 Agent，我想读取一份 program.md，以便了解完整的实验流程、约束规则和循环逻辑，从而无需人工干预地自主运行选股实验。

#### Acceptance Criteria

1. THE program.md SHALL 定义 Agent 的完整工作流程，包括：Setup 阶段、Fast_Track 筛组阶段、Single_Stock_Eval 阶段、Top_K 输出阶段、参数迭代阶段。
2. THE program.md SHALL 明确列出 Agent 可调整的参数范围：Horizon ∈ {1, 5}，Feature_Set ∈ {basic, full}，Train_Days ∈ {30, 60, 90}，Test_Days ∈ {10, 20}。
3. THE program.md SHALL 明确列出 Agent 不可修改的内容：现有 Python 源码（`src/`）、现有 Shell 脚本（`scripts/`）、数据库文件。
4. THE program.md SHALL 规定 Agent 在每次实验结束后必须将结果记录到 Experiment_Log，格式与 autoresearch/results.tsv 对齐。
5. THE program.md SHALL 包含"NEVER STOP"规则：实验循环开始后，Agent 不得主动暂停询问用户，直到被手动中断。
6. WHERE Agent 连续 3 次实验 ROI_Score 无提升，THE program.md SHALL 指导 Agent 切换参数维度（如从调 Horizon 切换到调 Feature_Set）。

---

### Requirement 2：Fast_Track 筛组阶段

**User Story:** 作为 Agent，我想快速筛选出"最可能赚钱的组"，以便将后续精评资源集中在高潜力分组上，避免全量遍历。

#### Acceptance Criteria

1. WHEN Agent 启动新一轮实验循环，THE Agent SHALL 首先调用 `bash scripts/run_fast_track_discovery.sh` 执行 Fast_Track 筛组。
2. THE Fast_Track 阶段 SHALL 只评估 3 个代表性 Group，每组只抽取 5 只股票，固定参数 Train_Days=60、Test_Days=20、Feature_Set=basic、Horizon=1。
3. WHEN Fast_Track 执行完毕，THE Agent SHALL 解析各组的 Overall Hit Rate 和 RMSE，结合 ROI 目标选出 1~2 个候选 Group。
4. IF Fast_Track 阶段所有 Group 的 Overall Hit Rate 均低于 50%，THEN THE Agent SHALL 在 Experiment_Log 中记录"筛组失败"并切换 Feature_Set 后重试一次。
5. THE Fast_Track 阶段 SHALL 在 30 分钟内完成；IF 超时，THEN THE Agent SHALL 终止当前 Fast_Track 并记录超时状态。

---

### Requirement 3：Single_Stock_Eval 单股精评阶段

**User Story:** 作为 Agent，我想对候选 Group 内的股票逐只运行完整回测，以便获得每只股票的精确 ROI_Score，用于最终 Top_K 排序。

#### Acceptance Criteria

1. WHEN Fast_Track 筛出候选 Group，THE Agent SHALL 对候选 Group 内每只股票依次调用 `bash scripts/run_single_stock_eval.sh <symbol> <Train_Days> <Horizon> <Feature_Set> <Test_Days>`。
2. THE Agent SHALL 调用 ROI_Parser 解析每只股票的 Eval_Log，提取 ROI、WinRate、AvgReturn 字段。
3. IF Eval_Log 中缺少 ROI 或 WinRate 字段，THEN THE Agent SHALL 将该股票标记为 `eval_failed` 并跳过，继续处理下一只。
4. THE Agent SHALL 调用 Score_Calculator 计算每只股票的 ROI_Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (Horizon / 5)。
5. WHEN Horizon=1 且某只股票 ROI_Score < 0，THE Agent SHALL 对该股票额外运行 Horizon=5 的评估，并取两次中 ROI_Score 较高的结果。
6. THE Single_Stock_Eval 阶段 SHALL 对每只股票的评估超时阈值设为 10 分钟；IF 超时，THEN THE Agent SHALL 标记为 `timeout` 并跳过。

---

### Requirement 4：ROI_Parser 日志解析

**User Story:** 作为 Agent，我想从 eval.log 中自动提取 ROI、WinRate、AvgReturn 等指标，以便无需人工读取日志即可计算 ROI_Score。

#### Acceptance Criteria

1. THE ROI_Parser SHALL 从 Eval_Log 文件中提取以下字段：ROI、WinRate、AvgReturn、RMSE（可选）。
2. WHEN Eval_Log 包含多个 Horizon 的结果，THE ROI_Parser SHALL 按指定 Horizon 参数过滤并只返回对应行的指标。
3. IF Eval_Log 文件不存在或为空，THEN THE ROI_Parser SHALL 返回结构化错误信息，包含文件路径和失败原因。
4. THE ROI_Parser SHALL 支持解析后再格式化输出（pretty-print）为标准 JSON，供 Score_Calculator 消费。
5. FOR ALL 有效的 Eval_Log 文件，解析后再格式化再解析 SHALL 产出等价的指标对象（round-trip 属性）。

---

### Requirement 5：Score_Calculator 评分计算

**User Story:** 作为 Agent，我想用统一的评分函数计算每只股票的 ROI_Score，以便跨实验、跨参数组合的结果可以直接比较。

#### Acceptance Criteria

1. THE Score_Calculator SHALL 按公式 Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (Horizon / 5) 计算 ROI_Score。
2. THE Score_Calculator SHALL 接受 ROI、WinRate、Horizon 三个输入，返回浮点数 ROI_Score，精度保留 4 位小数。
3. IF WinRate 输入值不在 [0, 1] 区间内，THEN THE Score_Calculator SHALL 返回错误，拒绝计算。
4. IF Horizon 输入值不在 {1, 5} 集合内，THEN THE Score_Calculator SHALL 返回错误，拒绝计算。
5. WHILE Agent 在同一实验循环内对同一股票用相同参数重复计算，THE Score_Calculator SHALL 返回相同的 ROI_Score（幂等性）。

---

### Requirement 6：Experiment_Log 实验记录

**User Story:** 作为用户，我想在早晨醒来后查看一份完整的实验日志，以便了解 Agent overnight 跑了哪些实验、哪些参数组合效果最好。

#### Acceptance Criteria

1. THE Agent SHALL 在每次 Single_Stock_Eval 完成后，将结果追加写入 `results.tsv`，格式为 Tab 分隔，包含字段：`timestamp`、`symbol`、`group`、`horizon`、`feature_set`、`train_days`、`roi`、`win_rate`、`roi_score`、`status`、`description`。
2. THE Experiment_Log SHALL 在 Agent 首次运行时自动创建，包含 header 行。
3. IF 某次实验 status 为 `eval_failed` 或 `timeout`，THEN THE Agent SHALL 在 `description` 字段记录失败原因，roi_score 填写 0.0000。
4. THE Experiment_Log SHALL 不被 git 追踪（加入 `.gitignore`），与 autoresearch/results.tsv 的处理方式一致。
5. WHEN Agent 完成一轮完整循环（Fast_Track + Single_Stock_Eval + Top_K 输出），THE Agent SHALL 在 Experiment_Log 末尾追加一行分隔记录，标记本轮结束时间和本轮最优 ROI_Score。

---

### Requirement 7：Top_K 输出

**User Story:** 作为用户，我想在每轮实验结束后得到一份 Top-K 推荐列表，以便直接用于实盘观察或下一步决策。

#### Acceptance Criteria

1. WHEN 一轮 Single_Stock_Eval 完成，THE Agent SHALL 按 ROI_Score 降序排列所有 `status=keep` 的股票，输出 Top-K（默认 K=10）到 `data/tasks/top_k_<timestamp>.csv`。
2. THE Top_K 输出文件 SHALL 包含字段：`rank`、`symbol`、`group`、`roi_score`、`roi`、`win_rate`、`horizon`、`feature_set`、`avg_return`。
3. IF 本轮有效评估股票数量少于 K，THEN THE Agent SHALL 输出全部有效股票，并在日志中记录实际输出数量。
4. THE Top_K 输出 SHALL 同时打印到终端，格式为人类可读的表格。
5. WHERE 用户在 program.md 中指定了 `min_roi_score` 阈值，THE Agent SHALL 只将 ROI_Score ≥ min_roi_score 的股票纳入 Top_K。

---

### Requirement 8：参数迭代与自主优化

**User Story:** 作为 Agent，我想在每轮实验后自主调整参数，以便在无人值守的情况下持续探索更优的参数组合，overnight 跑出更好的 ROI_Score。

#### Acceptance Criteria

1. WHEN 一轮实验的最优 ROI_Score 高于历史最优，THE Agent SHALL 保留当前参数组合，并在下一轮以该参数为基础做小幅变动。
2. WHEN 一轮实验的最优 ROI_Score 不高于历史最优，THE Agent SHALL 回退到历史最优参数，并切换另一个参数维度进行探索。
3. THE Agent SHALL 按以下优先级调整参数：首先调整 Horizon（1→5 或 5→1），其次调整 Feature_Set（basic→full），最后调整 Train_Days（60→90 或 60→30）。
4. IF Agent 已穷举所有参数组合（2×2×3=12 种）仍无提升，THEN THE Agent SHALL 在 Experiment_Log 中记录"参数空间已穷举"，并继续以当前最优参数重复运行以积累更多样本。
5. THE Agent SHALL 在每轮实验开始时，在终端打印当前实验编号、参数组合和历史最优 ROI_Score，格式类比 autoresearch 的实验摘要输出。

---

### Requirement 9：Setup 初始化阶段

**User Story:** 作为 Agent，我想在开始实验前完成环境检查和初始化，以便确保数据、脚本、日志文件都就绪，避免实验中途因环境问题失败。

#### Acceptance Criteria

1. WHEN Agent 启动，THE Agent SHALL 检查以下前置条件：`data/market.duckdb` 存在、`data/index_market.duckdb` 存在、`scripts/run_fast_track_discovery.sh` 可执行、`scripts/run_single_stock_eval.sh` 可执行。
2. IF 任意前置条件不满足，THEN THE Agent SHALL 打印缺失项列表并终止，不进入实验循环。
3. THE Agent SHALL 在 Setup 阶段与用户确认本轮实验的 run_tag（格式建议：`YYYYMMDD`，如 `20260601`），并创建对应的实验分支或目录。
4. THE Agent SHALL 在 Setup 阶段初始化 `results.tsv`（若不存在），写入 header 行后确认就绪。
5. WHEN Setup 阶段全部检查通过，THE Agent SHALL 打印"Setup OK，开始实验循环"并立即进入 Fast_Track 阶段，不再等待用户确认。

