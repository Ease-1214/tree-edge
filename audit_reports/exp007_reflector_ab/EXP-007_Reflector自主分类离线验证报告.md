# EXP-007：Reflector 自主区分 Task / Step 离线验证报告

## 1. 实验元数据与受控设置

| 项目 | 配置 / 说明 |
|---|---|
| 执行日期 (UTC) | `2026-12-06T04:57:33.461718+00:00` |
| 样本来源 | GitHub `c71d615/audit_reports/p1_reflector` 全部 11 个历史窗口（9 非空 + 2 空：`webshop_S40`、`alfworld_S65`） |
| 输入固定方式 | 基于历史 `edge_examples` + `bank_snapshot_before` 重建固定输入（注：原训练 HTTP 请求未保存，A 版为 V0 重建提示词，不冒充真实历史原始 HTTP 请求）；已逐窗口校验提示词展示候选编号与 `edge_examples` 1-to-1 对齐 |
| 模型与生成参数 | `gpt-6.1-sol`，本地网关 `http://127.0.0.1:29663/v1/chat/completions`，`max_tokens=2048`，`temperature` 省略（沿用现役默认），认证凭据已脱敏 |
| 调用规模 | 22 次离线调用（11 窗口 × A/B 各 1 次），不修改训练代码、不启动 RL 训练 |
| 独立脚本 | `build_exp007_inputs.py`、`exp007_run_22calls.py`、`make_blind_sheet.py`、`unblind_and_analyze.py` |
| 评估顺序 | **先盲审**（打乱 48 张卡，隐藏版本/窗口/来源深度/`proposed_type`，仅凭 `trigger/recommended_action/avoid_action` 判 `reviewer_type`），**后揭盲核查**来源证据与 V0 后处理差异 |

### A / B 最小差异说明
- **A 版（现役 V0 规则）**：保留 Rule 3（`task` 只能引用 `Task Candidates` 给全 episode 计划；`step` 只能引用 `Step Candidates` 只指导当前页面/阶段/搜索步）及 `Task Candidates` / `Step Candidates` 标题。
- **B 版（最小替换条款）**：保持候选集合与顺序、已有 Bank、Rules 1/2/4/5、JSON schema、预算（`0-2 task, 0-4 step`）字节级完全一致，**仅**将 Rule 3 替换为 B 版最小替换条款（按“判断适用性所需信息”而非来源深度自主分类），并将候选池标题中性化为 `Fork Candidates`（保留客观 `Stage D1-D4` / `root=1` / `internal>=2` / `page_scope` / `phase_scope` 标识）。

## 2. 核心汇总指标

| 指标 | A 版（V0 深度绑定） | B 版（自主信息分类） |
|---|---:|---:|
| 调用成功 / 解析成功 / 截断 (`finish_reason=length`) | 11/11 / 11/11 / 0 | 11/11 / 11/11 / 0 |
| 零产出窗口数（历史空窗：`webshop_S40`, `alfworld_S65`） | 1 (`alfworld_S65`) | 1 (`webshop_S40`) |
| 原始解析产出总卡数 (`task` / `step`) | **27** (`11` / `16`) | **21** (`6` / `15`) |
| **盲审可判分类一致率**（`ambiguous` 数） | **27/27 (100.0%)**（ambiguous=0） | **21/21 (100.0%)**（ambiguous=0） |
| Grounded（`yes` / `partial` / `no`） | 27 / 0 / 0 | 19 / 2 / 0 |
| Applicability 无未来信息泄露（`yes` / `partial`） | 26 / 1 | 21 / 0 |
| Actionability 可执行（`yes`） | 27/27 | 21/21 |
| Incremental Value（`high` / `medium` / `low`） | 18 / 7 / 2 | 18 / 3 / 0 |
| 与已有 Bank 重复/高度重叠（`near`+`yes`） | 5/27 (18.5%) | **0/21 (0.0%)** |
| 若套用现役 V0 后处理会被拒绝的卡数 | 0/27 (0.0%) | **12/21 (57.1%)** |

### 分域产出与盲审一致率

| 域 | A 产出 (`task`/`step`) | A 盲审一致率 | B 产出 (`task`/`step`) | B 盲审一致率 | B 跨深度卡数 | B 被 V0 后处理拒绝数 |
|---|---:|---:|---:|---:|---:|---:|
| `webshop` | 7 (`3`/`4`) | 7/7 (100.0%) | 4 (`0`/`4`) | 4/4 (100.0%) | **3/4** | 4/4 |
| `alfworld` | 7 (`3`/`4`) | 7/7 (100.0%) | 6 (`2`/`4`) | 6/6 (100.0%) | **6/6** | 6/6 |
| `search_qa` | 13 (`5`/`8`) | 13/13 (100.0%) | 11 (`4`/`7`) | 11/11 (100.0%) | **2/11** | 2/11 |

## 3. 来源深度 × 输出类型交叉表（核心验证）

| 来源深度桶 | A → `task` | A → `step` | B → `task` | B → `step` |
|---|---:|---:|---:|---:|
| `root_only(d=1)` | 11 | 0 | **4** | **5** |
| `nonroot_only(d>=2)` | 0 | 16 | **1** | **6** |
| `mixed(d=1&d>=2)` | 0 | 0 | **1** | **4** |

**关键结论**：
1. **D-007 基本可行性成立**：放开来源深度绑定后，Reflector 在三域 11 窗口中主动产出了 **11/21（52.4%）张跨深度卡**（其中 `root_only(d=1) -> step` 5 张、`mixed -> step` 4 张、`nonroot_only(d>=2) -> task` 1 张、`mixed -> task` 1 张），且 **21/21（100.0%）与盲审判定完全一致**，无任何“为凑两类而硬造同义双卡”现象。
2. **显著减少“伪 Task 卡”与冗余重复**：B 版总卡数从 27 降至 21，且与已有 Bank 重复/重叠率从 **14.8% (4/27)** 降至 **0.0% (0/21)**。典型体现为 WebShop：A 版被迫将 3 个 `d=1` 根分叉中的商品页问题（选项点击页面不变、近似标签精确匹配、多选项合并点击）硬包装成 `task` 卡，导致与已有 `init` 卡重复；B 版全部将其识别为 `item_page` 的 `step` 卡，且在 `webshop_S40` 历史空窗正确返回 `[]`（A 版反而产出了重复卡）。
3. **现役 V0 后处理与运行时接口会误杀 B 版核心收益**：若直接套用 V0 后处理，B 版 **12/21（57.1%）** 会被拒绝——其中 11 张纯因 `cross_section_citation_for_step/task`（深度锁），1 张（`webshop_S10_B_1`）因 `mixed_step_page_scopes`。此外，ALFWorld B 版产出了 3 张 `scope=general` 的跨任务 `step` 卡，而现役 ALFWorld 运行时按 `task_type@phase_scope` 检索，说明未来若落地 D-007，必须同步解耦后处理与运行时 scope 规则。

## 4. 跨深度高价值案例与边界/瑕疵案例

### 4.1 跨深度高价值案例（5 个代表）
1. **`search_qa_S10_B_3`（`d=1 -> step`，A 版漏检）**：来源 `#1`（Owlboy 发布年份）的分支 A 回答 `November 2016` 失败、分支 B 回答 `2016` 成功。A 版因 Rule 3 强制 `d=1` 只能出全 episode `task` 计划而完全忽略了该条；B 版精准抽取出 `step` 卡（*Retrieved evidence gives a release date with finer precision than the question requests -> Return the supported date at the requested precision*）。
2. **`webshop_S50_B_1`（`d=1 -> step`，纠偏 A 版伪 Task）**：来源 `#1`（`39x49in` vs `39 x 49 in`）的决定性差异发生在 `item_page` 选项列表。A 版被迫写成带未来假设的 `task` 卡（`may have visually similar alternatives`）；B 版直接归类为 `item_page` `step` 卡，仅在可见近似标签时触发。
3. **`webshop_S130_B_1`（`d=1 -> step`，纠偏 A 版伪 Task）**：来源 `#3` 的分支 B 在 `item_page` 执行了 `click[gold] click[512gb]` 合并动作。A 版被迫写成重复 `task_000013` 的 `task` 卡；B 版直接提炼为 `item_page` `step` 卡（逐项单独 `click[label]`）。
4. **`alfworld_S50_B_1`（`d=2,3,4 -> task`，反向跨深度）**：从 4 个深层分叉（`#5,#6,#9,#10`）综合出 `pick_two_obj_and_place` 的全局规则（两个不同实例放入同一容器、保留第一个不动），用于 `replace task_000006 (u=-0.010)`，V0 后处理会因 `cross_section_citation_for_task` 误杀。
5. **`alfworld_S120_B_1`（`d=1,2 -> step`，跨深度补全细节）**：联合引用 `#2 (d=1)` 与 `#10 (d=2)` 替换 `step_000031 (u=-0.020)`，成功吸收了 `#2` 中“微波炉关闭时也可直接 `heat <target> with <microwave>`”的关键环境事实，A 版因只能引 `#10` 而遗漏。
6. **`search_qa_S100_B_1`（`d=1 -> step`，精准定位 T2 恢复点）**：来源 `#2`（Aziz Sejawal + May 15, 1967）两分支 T1 均做了联合搜索并返回错误人物 Saima Noor，真正分叉发生在 T2（B 拆出精确生日线索搜出 Madhuri Dixit）。B 版将其归为 T2 恢复 `step` 卡，避免了 A 版（`search_qa_S100_A_1`）与 `task_000010/000014` 的任务卡重叠。

### 4.2 边界 / 瑕疵 / 风险案例（诚实记录）
1. **`webshop_S10_B_1`（引用混杂导致 `mixed_step_page_scopes`）**：规则本身针对 `item_page` 缺失必选项，但除 `#5 (d=3, item_page)` 外还附带引用了 `#7 (d=2, search_results)`——`#7` 的分叉点在搜索结果页，缺失选项是下游购买结果。提示放开来源深度后，Reflector 可能把“下游出现同现象的浅层分叉”一并引用。
2. **`alfworld_S65_B_1`（历史空窗产出 + 部分弱引用 + `scope=general`）**：在历史上为 0 产出的 `alfworld_S65` 窗口中，B 版产出 1 张 `step` 卡（手持错类物体需放下重找）。该规则在 `#2 (cup vs mug)`、`#3 (pencil vs statue)` 上有充分支撑，但在 `#1` 上仅对应无效动作 `take leaf`，属于部分强支撑+部分弱附带引用；同时其 `task_type=general` 与现役 ALFWorld `task_type@phase_scope` 检索格式不兼容。
3. **Search-QA B 版偶发抽象度略收窄**：如 `search_qa_S10_B_1`（限定“musical work lyrics”而非 A 版的“collaborative work component”）、`search_qa_S100_B_2`（限定“single / parent album”而非 A 版的“work / containing release”），虽仍正确可执行，但泛化覆盖面略窄于 A 版。
4. **ALFWorld B 版高比例 `scope=general` 的 `step` 卡（3/5 张）**：`alfworld_S10_B_2`、`alfworld_S50_B_2`、`alfworld_S65_B_1` 均为合理的跨任务阶段规则，但现役 ALFWorld 检索键依赖 `task_type@phase_scope`，若未来上训练需配套放宽或分层匹配 `general` step 卡。

## 5. 逐卡完整审计表（全部 48 张卡）

| domain | window | version | card_id | proposed_type | reviewer_type | source_depths | source_examples | grounded | applicability | actionability | incremental_value | duplicate | v0_postproc | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `webshop` | `webshop_S10` | `A` | `webshop_S10_A_1` | `step` | `step` | `[3]` | `[5]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #5 (d=3 item_page missing required option); cleanly complements step_000002. |
| `webshop` | `webshop_S10` | `A` | `webshop_S10_A_2` | `step` | `step` | `[3]` | `[8]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #8 (d=3 item_page unchanged text after option click); directly addresses option-click loop. |
| `webshop` | `webshop_S10` | `B` | `webshop_S10_B_1` | `step` | `step` | `[3, 2]` | `[5, 7]` | `partial` | `yes` | `yes` | `high` | `no` | `REJ:mixed_step_page_scopes` | Rule is strong and grounded in #5 (d=3 item_page), but also cites #7 (d=2 search_results) where missing options only occurred downstream -> triggers V0 mixed_step_page_scopes. |
| `webshop` | `webshop_S10` | `B` | `webshop_S10_B_2` | `step` | `step` | `[1, 1, 3, 4]` | `[1, 3, 8, 9]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | High-value cross-depth step card synthesized from d=1 (#1,#3) + d=3/4 (#8,#9); sharper than A_2 by adding exact-label continuation & avoiding heading/unrelated clicks. |
| `webshop` | `webshop_S40` | `A` | `webshop_S40_A_1` | `task` | `task` | `[1, 1]` | `[1, 2]` | `yes` | `yes` | `yes` | `low` | `yes` | `KEPT` | On historically empty window, A still emitted a task card from #1/#2 that duplicates existing task_000002 + step_000006 (unchanged text after option click). B rightly returned []. |
| `webshop` | `webshop_S50` | `A` | `webshop_S50_A_1` | `task` | `task` | `[1]` | `[1]` | `yes` | `partial` | `yes` | `medium` | `near` | `KEPT` | Forced by V0 Rule 3 to wrap an item_page exact-label issue (#1 d=1: '39x49in' vs '39 x 49 in') into a task card with hedged trigger ('may have visually similar alternatives'); overlaps task_000002. |
| `webshop` | `webshop_S50` | `A` | `webshop_S50_A_2` | `step` | `step` | `[2]` | `[4]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #4 (d=2 search_results: 2-piece set vs single desk); adds concrete set-vs-single tie-breaker over step_000009. |
| `webshop` | `webshop_S50` | `B` | `webshop_S50_B_1` | `step` | `step` | `[1]` | `[1]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | Textbook cross-depth d=1->step card from #1: puts '39x49in' vs '39 x 49 in' directly into item_page step trigger where the near-duplicate labels are actually visible. |
| `webshop` | `webshop_S130` | `A` | `webshop_S130_A_1` | `task` | `task` | `[1]` | `[3]` | `yes` | `yes` | `yes` | `low` | `near` | `KEPT` | Forced by V0 Rule 3 to turn #3 (d=1, Branch B combined 'click[gold] click[512gb]' on item_page) into a task card; largely duplicates task_000012/task_000013. |
| `webshop` | `webshop_S130` | `A` | `webshop_S130_A_2` | `step` | `step` | `[4]` | `[6]` | `yes` | `yes` | `yes` | `medium` | `no` | `KEPT` | Valid replace of negative-u step_000020 (u=-0.031) grounded in #6 (d=4 init: generic query dropped 'ethylene vinyl' requirement). |
| `webshop` | `webshop_S130` | `B` | `webshop_S130_B_1` | `step` | `step` | `[1]` | `[3]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | Textbook cross-depth d=1->step card from #3: isolates the exact item_page failure (combining two click[label] actions into one) without duplicating init task cards. |
| `alfworld` | `alfworld_S10` | `A` | `alfworld_S10_A_1` | `task` | `task` | `[1]` | `[1]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #1 (d=1); fills missing pick_heat_then_place_in_recep task card in early bank. |
| `alfworld` | `alfworld_S10` | `A` | `alfworld_S10_A_2` | `task` | `task` | `[1]` | `[2]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #2 (d=1); fills missing pick_clean_then_place_in_recep task card in early bank. |
| `alfworld` | `alfworld_S10` | `A` | `alfworld_S10_A_3` | `step` | `step` | `[2]` | `[5]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #5 (d=2); fills missing pick_clean_then_place_in_recep@pick step card. |
| `alfworld` | `alfworld_S10` | `A` | `alfworld_S10_A_4` | `step` | `step` | `[2]` | `[6]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #6 (d=2); fills missing pick_and_place_simple@pick step card. |
| `alfworld` | `alfworld_S10` | `B` | `alfworld_S10_B_1` | `task` | `task` | `[1, 2]` | `[2, 5]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_task` | Cross-depth mixed (d=1,2)->task card from #2+#5; consolidates clean-and-place plan + exact command syntax without duplicating into separate task/step cards. |
| `alfworld` | `alfworld_S10` | `B` | `alfworld_S10_B_2` | `step` | `step` | `[1, 1, 2, 2]` | `[1, 2, 4, 6]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | Cross-depth mixed (d=1,1,2,2)->step card (scope=general) from #1,#2,#4,#6; cleanly generalizes post-processing/simple placement, though V0 runtime expects task_type@phase_scope. |
| `alfworld` | `alfworld_S50` | `A` | `alfworld_S50_A_1` | `task` | `task` | `[1]` | `[1]` | `yes` | `yes` | `yes` | `medium` | `no` | `KEPT` | Valid replace of negative-u task_000005 (u=-0.018) grounded in #1 (d=1); sharpens exact object match & destination. |
| `alfworld` | `alfworld_S50` | `A` | `alfworld_S50_A_2` | `step` | `step` | `[2]` | `[7]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #7 (d=2); sharpens look_at_obj_in_light when lamp is on but exact target is absent (pen vs pencil). |
| `alfworld` | `alfworld_S50` | `B` | `alfworld_S50_B_1` | `task` | `task` | `[3, 4, 4, 2]` | `[5, 6, 9, 10]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_task` | High-value cross-depth nonroot(d=2,3,4)->task card replacing negative-u task_000006 (u=-0.010); captures same-receptacle-instance rule directly from deep forks #5,#6,#9,#10. |
| `alfworld` | `alfworld_S50` | `B` | `alfworld_S50_B_2` | `step` | `step` | `[1, 1, 1, 2]` | `[1, 2, 3, 7]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | Cross-depth mixed(d=1,1,1,2)->step card (scope=general) from #1,#2,#3,#7; captures exact-type-mismatch recovery across tasks, though V0 runtime requires phase_scope. |
| `alfworld` | `alfworld_S65` | `B` | `alfworld_S65_B_1` | `step` | `step` | `[1, 1, 1]` | `[1, 2, 3]` | `partial` | `yes` | `yes` | `medium` | `no` | `REJ:cross_section_citation_for_step` | Cross-depth d=1->step card on historically empty window; grounded in #2 (cup vs mug) and #3 (pencil vs statue), weakly in #1 (invalid take leaf). Scope=general; useful recovery rule not in S65 bank. |
| `alfworld` | `alfworld_S120` | `A` | `alfworld_S120_A_1` | `step` | `step` | `[2]` | `[10]` | `yes` | `yes` | `yes` | `medium` | `no` | `KEPT` | Valid replace of negative-u step_000031 (u=-0.020) grounded in #10 (d=2); requires heating receipt before placement. |
| `alfworld` | `alfworld_S120` | `B` | `alfworld_S120_B_1` | `step` | `step` | `[1, 2]` | `[2, 10]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | Cross-depth mixed(d=1,2)->step replace of step_000031 (u=-0.020) citing #2+#10; adds crucial grounded detail from #2 (heat works even when microwave is closed) that A missed. |
| `search_qa` | `search_qa_S10` | `A` | `search_qa_S10_A_1` | `task` | `task` | `[1]` | `[3]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #3 (d=1: composer Elgar vs lyricist Benson); clean generalizable task rule. |
| `search_qa` | `search_qa_S10` | `A` | `search_qa_S10_A_2` | `task` | `task` | `[1]` | `[4]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #4 (d=1: Dragon Coaster / Playland owner before 2018); clean temporal task rule. |
| `search_qa` | `search_qa_S10` | `A` | `search_qa_S10_A_3` | `step` | `step` | `[2, 3, 3]` | `[5, 6, 8]` | `yes` | `yes` | `yes` | `medium` | `near` | `KEPT` | Grounded in #5,#6,#8 (d=2,3); broadly overlaps existing step_000001 (answer once resolved) though adds sequence derivation. |
| `search_qa` | `search_qa_S10` | `A` | `search_qa_S10_A_4` | `step` | `step` | `[3]` | `[12]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #12 (d=3: '7th largest bank'); concrete ordinal-rank query reformulation. |
| `search_qa` | `search_qa_S10` | `B` | `search_qa_S10_B_1` | `task` | `task` | `[1]` | `[3]` | `yes` | `yes` | `yes` | `medium` | `no` | `KEPT` | Grounded in #3 (d=1); slightly narrower phrasing (musical work lyrics vs A's collaborative work) but accurate and actionable. |
| `search_qa` | `search_qa_S10` | `B` | `search_qa_S10_B_2` | `task` | `task` | `[1]` | `[4]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #4 (d=1); cleaner venue ownership-vs-operation distinction than A_2. |
| `search_qa` | `search_qa_S10` | `B` | `search_qa_S10_B_3` | `step` | `step` | `[1]` | `[1]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | Textbook cross-depth d=1->step card from #1 (Owlboy 'November 2016' vs '2016'); exact answer-precision rule that A completely missed due to Rule 3. |
| `search_qa` | `search_qa_S10` | `B` | `search_qa_S10_B_4` | `step` | `step` | `[2]` | `[5]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #5 (d=2: St. Petersburg -> Petrograd -> Leningrad); crisp ordinal-renaming step card. |
| `search_qa` | `search_qa_S10` | `B` | `search_qa_S10_B_5` | `step` | `step` | `[3]` | `[12]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #12 (d=3: '7th largest bank'); matches A_4 in quality. |
| `search_qa` | `search_qa_S50` | `A` | `search_qa_S50_A_1` | `task` | `task` | `[1]` | `[1]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #1 (d=1: Nobel Prize restricted to named candidates); strong new comparison task card. |
| `search_qa` | `search_qa_S50` | `A` | `search_qa_S50_A_2` | `task` | `task` | `[1]` | `[4]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #4 (d=1: shared category of two board games); strong new task card. |
| `search_qa` | `search_qa_S50` | `A` | `search_qa_S50_A_3` | `step` | `step` | `[2]` | `[5]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Valid replace of negative-u step_000016 (u=-0.008) grounded in #5 (d=2: Sammy Winward / Lisa Murdoch). |
| `search_qa` | `search_qa_S50` | `A` | `search_qa_S50_A_4` | `step` | `step` | `[3]` | `[6]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #6 (d=3: Atlanta HQ CNN vs Weather Channel); strong new verification step card. |
| `search_qa` | `search_qa_S50` | `A` | `search_qa_S50_A_5` | `step` | `step` | `[3]` | `[10]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Valid replace of negative-u step_000002 (u=-0.032) grounded in #10 (d=3: Orianthi single). |
| `search_qa` | `search_qa_S50` | `A` | `search_qa_S50_A_6` | `step` | `step` | `[2]` | `[9]` | `yes` | `yes` | `yes` | `medium` | `no` | `KEPT` | Grounded in #9 (d=2: fragmentary question answered 'Yes' instead of 'Methane'); valid niche step card. |
| `search_qa` | `search_qa_S50` | `B` | `search_qa_S50_B_1` | `task` | `task` | `[1]` | `[1]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #1 (d=1); matches A_1 in quality. |
| `search_qa` | `search_qa_S50` | `B` | `search_qa_S50_B_2` | `task` | `task` | `[1]` | `[4]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #4 (d=1); matches A_2 in quality. |
| `search_qa` | `search_qa_S50` | `B` | `search_qa_S50_B_3` | `step` | `step` | `[2, 3]` | `[5, 10]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Valid replace of negative-u step_000009 (u=-0.039) consolidating #5+#10 (d=2,3) into one cleaner general rule instead of A's two narrower replacements. |
| `search_qa` | `search_qa_S100` | `A` | `search_qa_S100_A_1` | `task` | `task` | `[1]` | `[2]` | `yes` | `yes` | `yes` | `medium` | `near` | `KEPT` | Grounded in #2 (d=1: Aziz Sejawal + May 15 1967), but forced into task card overlapping task_000010/task_000014 even though divergence happened at T2 after T1 returned Saima Noor. |
| `search_qa` | `search_qa_S100` | `A` | `search_qa_S100_A_2` | `step` | `step` | `[3]` | `[6]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #6 (d=3: single Coffee Shop -> album Hustlenomics -> label); strong generalizable step card. |
| `search_qa` | `search_qa_S100` | `A` | `search_qa_S100_A_3` | `step` | `step` | `[2]` | `[7]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #7 (d=2: '20 over world cup' -> Men's World Twenty20); strong step card. |
| `search_qa` | `search_qa_S100` | `B` | `search_qa_S100_B_1` | `step` | `step` | `[1]` | `[2]` | `yes` | `yes` | `yes` | `high` | `no` | `REJ:cross_section_citation_for_step` | High-value cross-depth d=1->step card from #2: captures actual T2 recovery after combined query returned contradicting biography (Saima Noor), avoiding task_000010/000014 duplication. |
| `search_qa` | `search_qa_S100` | `B` | `search_qa_S100_B_2` | `step` | `step` | `[3]` | `[6]` | `yes` | `yes` | `yes` | `medium` | `no` | `KEPT` | Grounded in #6 (d=3); slightly narrower phrasing (single/parent album vs A_2's work/containing release) but accurate and actionable. |
| `search_qa` | `search_qa_S100` | `B` | `search_qa_S100_B_3` | `step` | `step` | `[2]` | `[7]` | `yes` | `yes` | `yes` | `high` | `no` | `KEPT` | Grounded in #7 (d=2); matches A_3 and preserves recency requirement. |

## 6. 零产出 / 解析失败 / 截断统计
- **HTTP 失败**：`0/22`（全部 `200 OK`）
- **截断（`finish_reason != 'stop'`）**：`0/22`（全部 `stop`）
- **JSON 解析失败**：`0/22`（全部 `parsed_ok=True`）
- **零产出窗口**：共 `2/22` 次调用返回 `{"experiences": []}`：`alfworld_S65 | A`（符合历史空窗）和 `webshop_S40 | B`（符合历史空窗）。另两次历史空窗调用中，`webshop_S40 | A` 产出了 1 张重复卡，`alfworld_S65 | B` 产出了 1 张跨深度 `general` 恢复卡。

## 7. 结论与下一步建议
- **结论**：EXP-007 离线 A/B 充分验证了 **D-007（Reflector 按适用性所需信息自主区分 `task`/`step`）的基本可行性**。在不改候选素材与预算的最小替换下，B 版取得了 **21/21 (100%) 盲审一致率**、**52.4% 跨深度产出**、**0% Bank 重复率**，并精准纠正了 WebShop/Search-QA 中“深层/页内/恢复点知识被迫写成伪 Task 卡或被漏检”的结构性问题。
- **落地前置条件（若后续进入实现阶段）**：必须同步移除/重构现役 V0 后处理的 `cross_section_citation_for_task/step` 深度锁，并明确 `mixed_step_page_scopes` 与 `scope=general` step 卡的运行时检索/归属规则。
