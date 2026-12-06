# EXP-008：Reflector 素材完整性与结构性压缩验证报告

## 1. 实验元数据与受控设置

| 项目 | 配置 / 说明 |
|---|---|
| 执行日期 (UTC) | `2026-12-06T06:33:54.421514+00:00` |
| 复用样本 | 第一阶段：P1 / EXP-007 全部 11 个历史窗口（108 个固定候选 Fork、216 条代表轨迹）；第二阶段：每域 2 窗口共 6 窗口（`alfworld_S10/S120`、`webshop_S50/S130`、`search_qa_S10/S100`） |
| 版本定义 | **A 版**：EXP-007 B 版 Prompt（已解除 Task/Step 来源深度绑定）+ 现役 V0 轨迹格式化；**B 版**：保持分类规则、已有 Bank、候选集合与顺序、生成预算（`0-2 task, 0-4 step`）完全一致，仅替换为**完整行为骨架 + 精确文本观测去重** |
| 模型与参数 | `gpt-6.1-sol`，本地网关 `http://127.0.0.1:29663/v1/chat/completions`，`max_tokens=2048`，`temperature` 省略（与 EXP-007 一致），凭据已脱敏 |
| Token 计量说明 | A 版 11 窗口均使用 `gpt-6.1-sol` 实测 `prompt_tokens`；B 版 6 个第二阶段窗口使用 `gpt-6.1-sol` 实测 `prompt_tokens`，其余 5 窗口使用按域实测 `chars/token`（WebShop `2.370`、ALFWorld `2.502`、Search-QA `3.575`）估算并标注 `~` |
| 代码与训练边界 | 独立离线脚本构造与评测，不修改训练代码、不启动 RL、不重新采样轨迹 |

## 2. 第一阶段：11 窗口真实素材构造、Token 审计与完整性核验

### 2.1 11 窗口总表（字符数、Token 数、动作/观测数、压缩比例、逐条对齐）

| 窗口 | 案例数 | 原始双分支动作 → 骨架动作 (合并行数) | 观测出现次数 → 唯一观测 (去重率) | B 相对未压缩全量压缩比 | A 字符 / 实测 Token | B 字符 / Token（相对 A） | 逐条动作对齐 |
|---|---:|---|---|---:|---:|---:|:---:|
| `webshop_S10` | 9 | 196 → 184 (158) | 193 → 52 (-73.1%) | 0.373 (-62.7%) | 46,436 / 19,664 | 77,751 / ~32,802（估算） (~1.67x) | PASS (100%) |
| `webshop_S50` | 9 | 157 → 141 (121) | 150 → 50 (-66.7%) | 0.468 (-53.2%) | 42,226 / 18,110 | 71,727 / **27,207**（实测） (1.50x) | PASS (100%) |
| `webshop_S130` | 9 | 146 → 130 (125) | 139 → 57 (-59.0%) | 0.574 (-42.6%) | 45,760 / 18,500 | 80,860 / **29,168**（实测） (1.58x) | PASS (100%) |
| `webshop_S40` | 9 | 162 → 147 (102) | 156 → 46 (-70.5%) | 0.365 (-63.5%) | 40,197 / 17,367 | 60,972 / ~25,723（估算） (~1.48x) | PASS (100%) |
| `alfworld_S10` | 6 | 484 → 402 (346) | 411 → 134 (-67.4%) | 0.758 (-24.2%) | 31,471 / 14,026 | 47,147 / **19,298**（实测） (1.38x) | PASS (100%) |
| `alfworld_S50` | 10 | 720 → 609 (567) | 626 → 269 (-57.0%) | 0.709 (-29.1%) | 57,852 / 22,507 | 82,917 / ~33,136（估算） (~1.47x) | PASS (100%) |
| `alfworld_S120` | 10 | 798 → 672 (670) | 689 → 292 (-57.6%) | 0.669 (-33.1%) | 66,145 / 25,607 | 93,124 / **34,442**（实测） (1.35x) | PASS (100%) |
| `alfworld_S65` | 10 | 766 → 682 (649) | 699 → 298 (-57.4%) | 0.695 (-30.5%) | 64,988 / 24,880 | 86,832 / ~34,701（估算） (~1.39x) | PASS (100%) |
| `search_qa_S10` | 12 | 77 → 65 (62) | 49 → 33 (-32.7%) | 0.675 (-32.5%) | 79,732 / 22,950 | 84,226 / **24,895**（实测） (1.08x) | PASS (100%) |
| `search_qa_S50` | 12 | 72 → 60 (60) | 44 → 34 (-22.7%) | 0.774 (-22.6%) | 86,578 / 24,096 | 96,429 / ~26,972（估算） (~1.12x) | PASS (100%) |
| `search_qa_S100` | 12 | 74 → 62 (62) | 46 → 37 (-19.6%) | 0.811 (-18.9%) | 102,175 / 27,930 | 112,287 / **31,280**（实测） (1.12x) | PASS (100%) |

### 2.2 B 版输入开销结构拆分（按字符数占比）

| 窗口 | Instruction | Existing Bank | 案例元信息/结局/经验 | 共享前缀（仅展示一次） | 左右分支后续轨迹 | B 总字符 |
|---|---:|---:|---:|---:|---:|---:|
| `webshop_S10` | 1,970 (2.5%) | 843 (1.1%) | 6,920 (8.9%) | 17,101 (22.0%) | 50,504 (65.0%) | 77,751 |
| `webshop_S50` | 1,970 (2.7%) | 2,060 (2.9%) | 7,540 (10.5%) | 16,500 (23.0%) | 43,244 (60.3%) | 71,727 |
| `webshop_S130` | 1,970 (2.4%) | 5,223 (6.5%) | 7,607 (9.4%) | 16,763 (20.7%) | 48,884 (60.5%) | 80,860 |
| `webshop_S40` | 1,970 (3.2%) | 2,023 (3.3%) | 6,908 (11.3%) | 16,229 (26.6%) | 33,429 (54.8%) | 60,972 |
| `alfworld_S10` | 2,154 (4.6%) | 1,283 (2.7%) | 3,122 (6.6%) | 12,210 (25.9%) | 27,977 (59.3%) | 47,147 |
| `alfworld_S50` | 2,154 (2.6%) | 5,885 (7.1%) | 6,766 (8.2%) | 19,432 (23.4%) | 48,263 (58.2%) | 82,917 |
| `alfworld_S120` | 2,154 (2.3%) | 6,288 (6.8%) | 6,885 (7.4%) | 21,930 (23.5%) | 55,450 (59.5%) | 93,124 |
| `alfworld_S65` | 2,154 (2.5%) | 6,184 (7.1%) | 6,814 (7.8%) | 15,981 (18.4%) | 55,282 (63.7%) | 86,832 |
| `search_qa_S10` | 2,139 (2.5%) | 1,460 (1.7%) | 6,016 (7.1%) | 22,277 (26.4%) | 51,909 (61.6%) | 84,226 |
| `search_qa_S50` | 2,139 (2.2%) | 9,432 (9.8%) | 7,484 (7.8%) | 26,943 (27.9%) | 50,006 (51.9%) | 96,429 |
| `search_qa_S100` | 2,139 (1.9%) | 18,708 (16.7%) | 8,014 (7.1%) | 25,085 (22.3%) | 57,916 (51.6%) | 112,287 |

### 2.3 历史日志完整性与缺失/截断核查报告
1. **动作逐条对齐校验**：全部 11 窗口、108 个候选、216 条代表轨迹的 B 版输出经反解析校验，**100% 与原始 `success_turns`/`failed_turns` 动作序列逐条一致**（零动作丢失、连续重复段 `sX-sY (xN)` 精确可逆、不同非法动作从未合并）。
2. **历史保存观测无截断**：全量扫描 108 个候选的所有原始 `observation`，未发现日志写入阶段的截断标记（仅在 `search_qa_S10 #5` 中命中 Wikipedia 正文词 `omitted`）。
3. **历史注入经验快照完整**：全部 108 个候选的每一步若存在 `task_experience_ids`/`step_experience_ids`，其原始 `task_experiences`/`step_experiences` 文本快照均完整保存（缺失率为 `0`），不存在因后期 Bank 删除而错误显示为 `none` 的情况。
4. **明确标注的历史日志局限（不做推测补全）**：
   - **独立标量 `terminal_reward` 字段缺失**：原始逐 turn 字典未单独保存 `reward`/`env_score`。WebShop 通过解析末步购买回执 `Your score (min 0.0, max 1.0)` 获得精确分数（63/72 条轨迹有购买回执，9/72 未购买记为 `0.0 (no_purchase_max_steps)`）；ALFWorld 与 Search-QA 通过 `success_turns`/`failed_turns` 与 `paired_rollout.success_leaves/total` 交叉核验代表轨迹胜负，无歧义。
   - **Search-QA 历史 `valid=False` 日志标记**：Search-QA 部分正常中间 `<search>` 步在历史日志中被记为 `valid=False`（系上游日志字段习惯，非真实非法搜索），B 版按原始日志忠实保留而未私自改写。
   - **Search-QA 观测级 vs 段落级去重**：Search-QA 单次观测将 3 篇检索文档封装为同一个 `<information>{...}</information>` JSON 字符串，若两轮检索仅 1 篇不同则整体观测不重合，故观测去重率为 `19.6%–32.7%`（低于 ALFWorld `57.0%–67.4%` 与 WebShop `59.0%–73.1%`）；未来若增加**文档段落级精确去重**可进一步压缩且保持零信息损失。

## 3. 三个必选完整对照样例摘要（完整原文见 `exp008_three_cases.md`）

完整三样例（含原始历史轨迹、A 版实际展示素材、B 版完整展示素材）已独立保存于 [exp008_three_cases.md](./exp008_three_cases.md)，核心对比如下：

| 样例 | A 字符 / 估算 Token | B 字符 / 估算 Token | B 去重方式与压缩效果 | A 删除但 B 保留的关键信息 |
|---|---:|---:|---|---|
| **ALFWorld S120 Example 4** (`s117:q6:f2:d2`, `d=2`) | `3,025` / `~1,209` | `10,451` / `~4,177` (`3.45x`) | 动作 `95→93(92行)`；观测 `95→42`（观测字符 `8,358→3,318`，`-60.3%`） | A 将 Branch A 后续 **37 步**与 Branch B 后续 **41 步**各压成 1 句结果；B 完整保留了：(1) 初始房间全容器列表；(2) Branch A 曾把 `tissuebox 4` 放入 `cart 1`（s22）后又**主动拿回**放回 `countertop 1`（s25–s29）并错拿 `toiletpaper 1`；(3) Branch B 误拿 `dishsponge 1` 占满背包卡顿 33 步后在 s39 **放下无关物体恢复**并成功拿取 `tissuebox 3` 交付。
| **WebShop S50 Candidate #5** (`s49:q0:f5:d3`, `d=3`) | `2,418` / `~1,020` | `5,533` / `~2,334` (`2.29x`) | 动作 `19→17(15行)`；观测 `18→4`（观测字符 `12,587→2,920`，`-76.8%`） | A 删除了：(1) `s1` 完整搜索结果页（1,169 字符，10 个候选商品）；(2) `s12` 非法动作正文（A 截断为 60 字符，掩盖了实际错误闭合标签 `<action>click[women] <action>`）；(3) 完整购买回执字段。且 B 用 `[same displayed text as O2]` 替代 A 的 `(same item page)`，避免将相同页面文本误解为隐藏选中状态未变。
| **Search-QA S10 Example 5** (`s9:q254:fork:R`, `d=2`) | `4,721` / `~1,321` | `5,557` / `~1,554` (`1.18x`) | 动作 `5→4(4行)`；观测 `3→2`（观测字符 `6,509→4,345`，`-33.2%`） | A/B 均保留完整搜索文档，B 额外保留了完整原始 `<information>` JSON 封装、共享前缀精确引用 `[same displayed text as O1]`、精确代表叶子终局奖励与 `source=interference` 标签；同时暴露出 `O1`/`O2` 共享 2 篇完全相同 Doc 但因 Doc 2 不同未触发整观测去重，指明了段落级精确去重的优化方向。

## 4. 第二阶段：6 窗口离线 A/B 结果（12 次 API 调用）

### 4.1 逐窗口调用指标（实测 Token、延迟、卡片产出、错误/截断）

| 窗口 | A 实测输入/输出 Token | B 实测输入/输出 Token (B/A) | A 卡片数 (`task`/`step`) | B 卡片数 (`task`/`step`) | A/B 耗时 (s) | 错误 / 截断 |
|---|---:|---:|---:|---:|---:|:---:|
| `alfworld_S10` | 14,026 / 340 | **19,298** / 528 (`1.38x`) | 2 (`2`/`0`) | **3** (`1`/`2`) | 13.5 / 16.09 | 0 / 0 |
| `alfworld_S120` | 25,607 / 196 | **34,442** / 401 (`1.35x`) | 1 (`0`/`1`) | **2** (`0`/`2`) | 7.68 / 12.79 | 0 / 0 |
| `webshop_S50` | 18,110 / 204 | **27,207** / 337 (`1.50x`) | 1 (`0`/`1`) | **2** (`0`/`2`) | 10.7 / 10.35 | 0 / 0 |
| `webshop_S130` | 18,500 / 178 | **29,168** / 163 (`1.58x`) | 1 (`0`/`1`) | **1** (`0`/`1`) | 8.9 / 5.66 | 0 / 0 |
| `search_qa_S10` | 22,950 / 824 | **24,895** / 741 (`1.08x`) | 5 (`2`/`3`) | **5** (`2`/`3`) | 18.65 / 18.23 | 0 / 0 |
| `search_qa_S100` | 27,930 / 439 | **31,280** / 515 (`1.12x`) | 2 (`0`/`2`) | **3** (`0`/`3`) | 10.86 / 13.71 | 0 / 0 |

### 4.2 匿名审查汇总（全部 28 张卡：A=12、B=16）

| 指标 | A 版（现役素材，n=12） | B 版（完整骨架+去重，n=16） |
|---|---:|---:|
| 经验正确性 (`yes`) | 12/12 (100.0%) | 16/16 (100.0%) |
| 来源证据充分性 (`sufficient`) | 12/12 (100.0%) | 16/16 (100.0%) |
| 适用条件准确性 (`yes`) | 12/12 (100.0%) | 16/16 (100.0%) |
| 可执行性 (`yes`) | 12/12 (100.0%) | 16/16 (100.0%) |
| 高增量价值 (`high` / `medium` / `low`) | 9 / 3 / 0 | **13** / 3 / 0 |
| 与已有 Bank 重叠 (`near`+`yes`) | 1/12 | 1/16 |
| **发现 A 版素材中不可见的关键行为规律** | 0/12 | **3/16（分布在 ALFWorld S10/S120 与 WebShop S50）** |
| 错误归因于某动作或经验 (`yes`) | 0/12 | 0/16 |

## 5. 关键具体案例对比（收益与局限并重）

### 5.1 B 版发现了 A 版素材中不可见的关键规律（3 个实证案例）
1. **`alfworld_S10_B_2`（`M28`，来源 `#4`, `d=2`）**：
   - **A 版素材盲区**：A 版将 Branch B 分叉后 18 步压缩为一句 `+18 downstream steps -> rep failed`，完全看不到失败原因，因此 A 版完全忽略了 `#4`。
   - **B 版完整骨架发现**：展示出 Branch B 放完第一个 `toiletpaper 1` 后，没有回已知来源 `dresser 1` 拿取已观察到的 `toiletpaper 2`，反而在 `drawer 1` 执行了非法复合动作 `take toiletpaper 2 from drawer 1 put toiletpaper 2 in drawer 1`。B 版据此精准提炼出高价值 `step` 卡：**“当第一个目标已放置且第二个目标位置已知时，应先从已知来源 `take` 第二个目标再移动到同一目的地，切勿未拿取直接移动或在别处瞎找。”**
2. **`alfworld_S120_B_2`（`M20`，来源 `#1`, `d=1`）**：
   - **A 版素材盲区**：A 版对 `d=1` 轨迹硬截断在 40 步（`... [10 remaining steps truncated]`），丢失了终局阶段的行为细节，A 版未能从 `#1` 提炼规则。
   - **B 版完整骨架发现**：展示完整 50 步轨迹，发现双目标分放于两个不同 `armchair` 容器而未合并的失败模式，精准产出新 `step` 恢复卡：**“当两个同类目标被分放在目标类型的不同容器时，取其中一个移至另一个所在容器合并，勿将分放视作完成。”**
3. **`webshop_S50_B_2`（`M25`，来源 `#2,#3,#4,#7`, `replace step_000003`）**：
   - **A 版素材盲区**：A 版把 `d=2 search_results` 分叉（`#4`, `#7`）的下游 `item_page` 动作全部折叠为单行 `Purchased ... options={} | score=0.1667`，掩盖了商品页完全缺少选项控件且 Agent 仍点击 ASIN/直接购买的行为。
   - **B 版完整骨架发现**：完整保留了 `#4/#7` 下游商品页动作与购买结果，成功触发对负效用卡 `step_000003 (u=-0.013)` 的精准 `replace`，补齐了“商品页完全无选项控件时返回搜索、勿点击不存在选项或硬买”的规则。

### 5.2 未观察到显著增益或 B 版略窄的场景（诚实记录）
1. **`search_qa_S10`（A/B 均 5 卡，A 的 `A_3` 反而略宽于 B 的 `B_1`）**：Search-QA 原 V0 素材本身保留了完整搜索段落，因此 B 的信息增量最小（Token 仅 `+8.5%`）；在本次调用中，A 的 `search_qa_S10_A_3`（`M14`, `ex=[1,2]`）同时覆盖了年份精度（`#1`）与“返回目标属性而非中间实体”（`#2`），而 B 的 `search_qa_S10_B_1`（`M03`, `ex=[1]`）仅覆盖了 `#1`。
2. **`webshop_S130`（A/B 均 1 卡，完全等价）**：两版均仅从 `#3` 提取出“多选项分别单独 `click[label]`”，B 版多消耗 `+57.7%` 输入 Token（`29,168` vs `18,500`）但未带来额外新卡。
3. **`search_qa_S100`（B 3 卡 vs A 2 卡）**：B 多产出 1 张 `#7`（非正式赛事名改写为正式赛事名），但 `#7` 在 A 版中信息同样完整（且 EXP-007 B 版曾产出该卡），属于正常采样波动而非 A 版素材缺失所致。
4. **长上下文代价**：在 ALFWorld/WebShop 上，B 版实测输入 Token 为 A 版的 `1.35x–1.58x`（最高 `34,442` tokens），但未引发任何幻觉、错归因或质量退化，且全部远低于模型上下文上限。

## 6. 第二阶段逐卡完整匿名审查表（全部 28 张卡）

| blind_id | window | ver | card_id | type | action | ex (depths) | correct | evidence | app | act | inc_val | dup | hidden_in_A | misattr | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `M26` | `alfworld_S10` | `A` | `alfworld_S10_A_1` | `task` | `add` | `[2, 5]` `[1, 2]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #2/#5; clean pick_clean task card. |
| `M08` | `alfworld_S10` | `A` | `alfworld_S10_A_2` | `task` | `add` | `[6]` `[2]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #6; clean pick_and_place_simple task card. |
| `M10` | `alfworld_S10` | `B` | `alfworld_S10_B_1` | `task` | `add` | `[2, 5]` `[1, 2]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #2/#5; adds explicit edge case when target starts at destination. |
| `M28` | `alfworld_S10` | `B` | `alfworld_S10_B_2` | `step` | `add` | `[4]` `[2]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`YES`** | `no` | KEY B-ONLY DISCOVERY: #4 downstream 18 steps (hidden by V0 summary in A) revealed Branch B failed via invalid direct move/take at drawer instead of taking toiletpaper 2 from known dresser 1. |
| `M06` | `alfworld_S10` | `B` | `alfworld_S10_B_3` | `step` | `add` | `[6]` `[2]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #6; step-level placement card (A framed #6 as task-level). |
| `M23` | `alfworld_S120` | `A` | `alfworld_S120_A_1` | `step` | `replace(step_000031)` | `[2, 10]` `[1, 2]` | `yes` | `sufficient` | `yes` | `yes` | `medium` | `no` | **`no`** | `no` | Valid replace of step_000031 (u=-0.020) from #2/#10. |
| `M05` | `alfworld_S120` | `B` | `alfworld_S120_B_1` | `step` | `replace(step_000031)` | `[2, 10]` `[1, 2]` | `yes` | `sufficient` | `yes` | `yes` | `medium` | `no` | **`no`** | `no` | Valid replace of step_000031 (u=-0.020) from #2/#10; explicitly requires environment confirmation. |
| `M20` | `alfworld_S120` | `B` | `alfworld_S120_B_2` | `step` | `add` | `[1]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`YES`** | `no` | KEY B-ONLY DISCOVERY: #1 full 50-step trajectory (truncated at 40 steps in A) showed two creditcards split across two armchairs; B extracted sharp split-destination recovery step card. |
| `M01` | `webshop_S50` | `A` | `webshop_S50_A_1` | `step` | `add` | `[1]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #1; exact-label disambiguation on item_page. |
| `M17` | `webshop_S50` | `B` | `webshop_S50_B_1` | `step` | `add` | `[1]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #1; exact-label disambiguation on item_page. |
| `M25` | `webshop_S50` | `B` | `webshop_S50_B_2` | `step` | `replace(step_000003)` | `[2, 3, 4, 7]` `[1, 1, 2, 2]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`YES`** | `no` | KEY B-ONLY DISCOVERY: full downstream item_page actions in #4/#7 (collapsed to 1-line purchase summary in A) enabled B to sharpen/replace negative-u step_000003 (u=-0.013) for missing option controls. |
| `M12` | `webshop_S130` | `A` | `webshop_S130_A_1` | `step` | `add` | `[3]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #3; separate click commands on item_page. |
| `M19` | `webshop_S130` | `B` | `webshop_S130_B_1` | `step` | `add` | `[3]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #3; separate click commands on item_page (matches A). |
| `M27` | `search_qa_S10` | `A` | `search_qa_S10_A_1` | `task` | `add` | `[3]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `medium` | `no` | **`no`** | `no` | Grounded in #3; musical work lyricist vs composer. |
| `M24` | `search_qa_S10` | `A` | `search_qa_S10_A_2` | `task` | `add` | `[4]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #4; facility owner/operator before transition (task-level). |
| `M14` | `search_qa_S10` | `A` | `search_qa_S10_A_3` | `step` | `add` | `[1, 2]` `[1, 1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #1/#2; covers BOTH year precision (#1) and award-vs-entity (#2) — slightly broader than B_1. |
| `M21` | `search_qa_S10` | `A` | `search_qa_S10_A_4` | `step` | `add` | `[5, 6, 8]` `[2, 3, 3]` | `yes` | `sufficient` | `yes` | `yes` | `medium` | `near` | **`no`** | `no` | Grounded in #5/#6/#8; stop-searching rule (near-overlap with step_000001). |
| `M11` | `search_qa_S10` | `A` | `search_qa_S10_A_5` | `step` | `add` | `[12]` `[3]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #12; explicit ordinal rank reformulation. |
| `M03` | `search_qa_S10` | `B` | `search_qa_S10_B_1` | `task` | `add` | `[1]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #1; clean year-precision rule, but narrower than A_3 (did not also cover #2). |
| `M02` | `search_qa_S10` | `B` | `search_qa_S10_B_2` | `task` | `add` | `[3]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `medium` | `no` | **`no`** | `no` | Grounded in #3; song lyricist vs composer (matches A_1). |
| `M13` | `search_qa_S10` | `B` | `search_qa_S10_B_3` | `step` | `add` | `[5, 6, 8]` `[2, 3, 3]` | `yes` | `sufficient` | `yes` | `yes` | `medium` | `near` | **`no`** | `no` | Grounded in #5/#6/#8; stop-searching rule (near-overlap with step_000001, matches A_4). |
| `M04` | `search_qa_S10` | `B` | `search_qa_S10_B_4` | `step` | `add` | `[4]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #4; framed as step-level trigger from retrieved passages (vs A_2 task-level). |
| `M09` | `search_qa_S10` | `B` | `search_qa_S10_B_5` | `step` | `add` | `[12]` `[3]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #12; explicit ordinal rank reformulation (matches A_5). |
| `M22` | `search_qa_S100` | `A` | `search_qa_S100_A_1` | `step` | `add` | `[2]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #2; T2 recovery when combined query returns contradicting biographies. |
| `M15` | `search_qa_S100` | `A` | `search_qa_S100_A_2` | `step` | `add` | `[6]` `[3]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #6; single -> parent album label lookup. |
| `M16` | `search_qa_S100` | `B` | `search_qa_S100_B_1` | `step` | `add` | `[2]` `[1]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #2; T2 recovery when combined query returns contradicting biographies (matches A_1). |
| `M18` | `search_qa_S100` | `B` | `search_qa_S100_B_2` | `step` | `add` | `[6]` `[3]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #6; single -> containing album label lookup (matches A_2). |
| `M07` | `search_qa_S100` | `B` | `search_qa_S100_B_3` | `step` | `add` | `[7]` `[2]` | `yes` | `sufficient` | `yes` | `yes` | `high` | `no` | **`no`** | `no` | Grounded in #7; formal competition format name preserving recency (also visible in A; A omitted in this run due to sampling variance). |

## 7. 结论与工程建议
1. **可行性全面验证**：完整行为骨架 + 精确文本观测去重在全部 11 个窗口上实现 **100% 动作逐条对齐**与 **19.6%–73.1% 观测去重**，实测输入规模 `19.3k–34.4k` tokens（仅为现役的 `1.08x–1.58x`），完全在 `gpt-6.1-sol` 上下文容量内，无需任何 LLM 摘要或有损截断。
2. **质量显著受益于深层行为可见性且无退化**：在第二阶段 12 次离线对比中，B 版保持 `100%` 正确性、`0` 错归因，并在 ALFWorld (`S10`, `S120`) 与 WebShop (`S50`) 上实证捕获了 **3 条 A 版因阶段切片/40步截断/单行折叠而完全不可见的高价值规律**；在信息本就完整的 Search-QA 上与 A 版质量持平。
3. **后续可叠加的无损优化**：Search-QA 可进一步升级为**文档段落级精确去重**（对 `<information>` 内重复 `Doc` 按编号引用），在不损失任何字符的前提下进一步压缩输入 Token。
