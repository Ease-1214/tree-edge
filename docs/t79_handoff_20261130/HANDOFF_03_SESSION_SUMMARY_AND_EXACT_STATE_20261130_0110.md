# 交接文档 03：全链路梳理进度、现网代码状态与断点交接（2026-11-30 01:10）

> **文档目的**：供新对话无缝接手当前正在进行的 **“从头到尾逐步梳理确认（共 4 步）”**，完整保留三台服务器实时状态、已落盘代码改动与备份路径、今日实验真实数据，以及**本轮在第三步“平局分数处理”上犯错导致中断的精确断点**。

---

## 一、给接手 Agent 的沟通与行事铁律（必读！）

1. **语言风格**：用**严肃、准确、直白的专业中文**。
   - **严禁**堆砌底层变量名/函数名黑话绕晕用户；
   - **严禁**使用“跑游戏”、“路口”、“小纸条”等轻浮儿戏比喻；
   - **严禁**报喜不报忧、自作聪明抢跑，或发现问题后从一个极端跳到另一个极端（如先过度复杂化搞领域词表补丁，被指出后又把基础防废话护栏全删光）。
2. **节奏控制**：严格按**“每次只讲清一个模块、篇幅克制、请用户确认后再进入下一步”**推进，绝不一次倾倒长篇大论。
3. **代码诚实性**：说任何机制前必须先核对真实源码，**绝不允许把“设想中该怎么做”说成“代码现在就是这么做的”**。

---

## 二、服务器实时状态与硬件安全红线（2026-11-30 01:10 核实）

| 服务器 | 安全红线（一票否决） | 当前实时状态 |
| :--- | :--- | :--- |
| **`248`**<br>`zehao@172.18.167.248` | **GPU 7 硬件故障，严禁执行 `nvidia-smi`、`pynvml` 或任何 NVML 探针！** 严禁触碰 GPUs `4–7`；单次 SSH 必加 `"-o" "ClearAllForwardings=yes"`。 | • **GPUs `0, 1, 2, 3` 完全空闲**（无在跑训练，无残留后台子代理）。<br>• 16 个环境端口 `:29811–29826`、向量服务 `:29700`、反思网关 `:29663` 全部在线。<br>• 旧正式跑归档目录：`/home/zehao/echo-collab/T079/alfworld-phase-tree-v2-1.5b-formal-clean-150s-4x3090-248-20261128`（含 `S1–S144` 指标与检查点 `S60/S140`）。 |
| **`251`**<br>`zehao@172.18.167.251` | 单次 SSH **必加 `"-o" "ClearAllForwardings=yes"`**；仅允许看 GPUs `5, 6`，**严禁打断在跑进程（`PGID 1992122`）或触碰 GPU 7**。 | • **WebShop 1.5B 二值统一版在线训练正常推进至 `S59/150`**。<br>• 无库验证曲线持续创新高：`S10 3.91%` → `S20 16.41%` → `S30 32.03%` → **`S50 36.72%`**（`task_score = 0.6362`，远超旧版同期）。 |
| **`31`**<br>`zehao@172.18.166.31` | 单次 SSH **必加 `"-o" "ClearAllForwardings=yes"`**；仅用 GPU `2`，严禁碰 GPUs `0, 1, 3` 及在跑进程（`PGID 2435865`）。 | • **Search-QA 7B 统一版在线训练正常推进至 `S22/200`**，代码与进程 100% 未动。 |
| **`249`** | **严禁触碰任何 GPU**。 | 未触碰。 |

---

## 三、逐步梳理进度与当前中断点（新对话直接从【第三步】接手！）

用户要求按以下 **4 步** 从头到尾逐项理清并确认：
1. **第一步：采样与经验注入方式（对比舍友 GRASP）** — ✅ **已确认通过**
2. **第二步：第一条腿——经验提取与生成** — ✅ **核心规则已确认（代码与单测已就位，待展示真实抽样结果）**
3. **第三步：第二条腿——经验评估、检索与淘汰更新** — 🔴 **当前中断点（因平局分数解释出错中断）**
4. **第四步：三台机器收口确认与后续启动安排** — ⏳ **待进行**

### 1. 已确认结论汇总（第一步 & 第二步）
- **第一步（已确认）**：
  - 采样结构：每题先跑 4 条无经验自然轨迹，未全对（$\le 3/4$）时在宏观阶段起点原地克隆分叉（左支无经验、右支注经验）。
  - 作用域：**任务经验**在第 1 阶段起点注入右支后**贯穿全程**；**阶段经验**在后续阶段起点注入右支后**仅覆盖当前宏观阶段**，跨入下一阶段撤除重搜。
  - *(附注：对比 GRASP 论文截图发现 Actor 提示词有一处关键差异——GRASP 在经验下方写的是 `Warning: These experiences may be outdated. Use them only if they align with your current observation.`，我方当前写的是静默采用且不在 `<think>` 引用；后续可由用户决定是否融合。)*
- **第二步（已确认规则并落盘通过单测）**：
  - 对比素材三任务统一：分叉前历史 + 分叉点当前观测 + 从分叉点往后的一条成功轨迹与一条失败轨迹 + 右支新注经验。
  - **具身选样已拉直**：第 1 阶段分叉按**整局终局成败**定正负；第 2 阶段及以后分叉**直接按当前单阶段的完成与否及步数快慢**定正负（去掉了原先绕弯子的先看终局再打补丁逻辑）。
  - **后处理边界已收干净**：只做实例号/ASIN 脱敏、修正误标类型/自动按分叉观测打阶段标签（`pick / process / place`）、不合格整条丢弃；**已删除具身硬截后半句正则（`_CROSS_PHASE_TAIL_RE`）与电商乱替 `$数字` 为 `<price limit>` 的操作**。
  - *待补动作*：之前派出的子代理已完成上述修改并通过全量单测（`248` **`43/43` 通过**，`251` **`15/15` 通过**），在调取实时反思返回样本前被叫停；新对话可在合适时机用 1 次只读脚本把抽出的真实分叉与返回经验原文列给用户过目。

### 2. 🔴 当前中断点复盘（第三步：平局分数怎么处理？）

- **本轮我犯蠢出错的地方（新对话严禁再犯！）**：
  用户在第三步追问 **“之前那个平局分数怎么处理？”** 时，我在最后一条回复里说了违背当前真实代码的糊涂话：
  1. **真实代码现状**（`agent_system/tree/core.py` `QuestionEvidence.merge_window` L512–538）：
     - 单次分叉若左右动作相同（`same_action`）则剔除不记；若动作不同但结果打平（`0:0` 全败或 `1:1` 全胜），记 `0.0` 放进 `credits` 一起求算术平均 `delta = mean(credits)`。
     - 当整轮 5 步汇总 `delta == 0.0` 时，**当前代码照常执行了 `new = (1 - effective_beta) * old + effective_beta * 0.0`**（即**会用 `0` 把旧负分往回冲淡**！我上一条却胡说“不拿 `0` 去冲淡负分”）。
     - 更关键的是：在高平局率任务（如电商 `251` 实测 `91.6%` 分叉是 `0:0` 或 `1:1` 平局）中，只要 5 步窗口里偶发 1 次正分使 `delta > 0`，`consecutive_negative_windows` 就会立刻**清零归 `0`**！因此我上一条说“光靠连负 4 轮就能稳稳清掉电商 `-0.0044` 坏卡”**在数学上是错的**（`251` 线上 `step_000003` 用了 641 次、171 题真实均值 `-0.0318`、统计置信上限 `upper_2se = -0.0031 < 0`，但到 `S50` 滑动效用仍为 `-0.00445`、`consecutive_negative_windows` 仅为 `1`，确实没有被连负 4 轮删掉！）。

- **新对话接手时该如何清爽讲明“平局处理”**：
  直接向用户实事求是说明当前代码与 GRASP 的真实做法，并给出清晰选项由用户定夺：
  1. **单次分叉平局有两类性质完全不同**：
     - **`1:1`（两边都做对）或半对打平**：属于有效对照，记 `0` 合理；
     - **`0:0`（这道题太难或前面已经歪了，左右两边全军覆没得 0 分）**：电商 `91%` 的平局大头其实是 `0:0` 全败（两边都没买对）——这类分叉其实**无法区分右边经验到底好不好**，全塞进分母记 `0` 就会把真实正负信号稀释 10 倍。
  2. **给用户的 3 个干净选项（二选一或保持现状）**：
     - **方案 A（最直接去稀释）**：计算经验效用时，剔除 `0:0`（左右子树成功率均为 `0` 的全败盲撞分叉），只在至少一边产生正回报（能分出高低或两边都做对）的分叉上计分——这样坏卡和好卡的分数都不会被 90% 的全零局稀释，三任务原有的 `-0.05` 删除线和 `-0.02` 改写线直接就能正常工作；
     - **方案 B（保留单次 `0:0` 进分母，仅在淘汰/改写判据加一条现成统计量）**：不动打分公式，直接利用 `core.py` 已经算好的 `tree_question_statistics.upper_2se < 0`（题目数 $\ge 15$ 且均值加 2 倍标准误仍 `< 0`）判定为负效用卡；
     - **方案 C（暂不改电商，只观察 `251` 跑完 `S150`）**。

---

## 四、已落盘代码文件清单与 `.bak` 备份对照表

### 1. `248` 具身仓：`/home/zehao/echo-collab/T079/tree-edge-alfworld-v2`（`43/43` 单测通过）
所有原始版本均保留 `.bak_20261129_leg1` / `.bak_20261129_leg12` 备份：
- [alfworld_reflector_v3.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/agent_system/memory/alfworld_reflector_v3.py)：对齐 Search-QA 4 条准则 + 禁复述题面常识 + 洗/热/冰电器严格对应；后处理从分叉 `anchor_obs` 自动定死 `phase_scope`（`pick / process / place`），无截句正则。
- [reflector_selection_v3.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/agent_system/tree/reflector_selection_v3.py)：`D=1` 按终局成败定正负，`D>=2` 直接按当前单阶段完成与步数效率定正负；修复 `natural_phase_buckets=True` 下已破零家族误入 `0%` 池问题及 `D4` 桶游标初始化。
- [alfworld_phase_runner.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/agent_system/tree/alfworld_phase_runner.py)：记录 `last_milestone_type`，`Step` 检索作用域改为 `f"{data_source}@{ms}"`，开启 `step_credit_mode="local_phase"`。
- [core.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/agent_system/tree/core.py)：新增 `step_credit_mode="local_phase"`（`D>=2` 按单阶段成败与步数记 `+1 / -1 / 0`）。
- [experience_memory.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/agent_system/memory/experience_memory.py)：支持 `@phase` 子作用域硬过滤、同抽屉 `0.88` 余弦近似去重（`EDGE_SEMANTIC_DEDUP_SIM`）、UCB 分母先验平滑（`EDGE_UCB_PRIOR_N`）。
- [training.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/agent_system/tree/training.py)：半保护期（`protect // 2 = 10` 步）向反思器开放负分 `replace`，满保护期（`20` 步）硬淘汰；`merge_window` 僵尸阈值设为 `-0.005`。
- [test_alfworld_leg1_fixes.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/tests/tree/test_alfworld_leg1_fixes.py) & [test_alfworld_phase_tree.py](file:///home/zehao/echo-collab/T079/tree-edge-alfworld-v2/tests/tree/test_alfworld_phase_tree.py)：新增与更新单测，全部 `43 passed`。

### 2. `251` 电商仓：`/home/zehao/echo-collab/T079/tree-edge-webshop-phase`（`15/15` 单测通过，未动在跑进程）
备份文件：`webshop_reflector_v3.py.bak_20261129_init_task`、`webshop_reflector_v3.py.bak_20261130_noprice`
- [webshop_reflector_v3.py](file:///home/zehao/echo-collab/T079/tree-edge-webshop-phase/agent_system/memory/webshop_reflector_v3.py)：① 纯初始搜索 `search[...]` 规则误标 `step` 时自动归正为 `task`；② `strip_webshop_asins` 仅剥离 `b0...` 商品编号，不再替换 `$数字` 造成语病。

---

## 五、本会话关键实测数据备查

1. **具身 134 局 `valid_unseen` 固定旧权重外挂评测（4×3090 确定性贪心）**：
   - `global_step_60`：`NO_BANK = 51/134 (38.06%)` ｜ `OLD_BANK = 42/134 (31.34%, -6.72 pt)` ｜ 修正阶段隔离后 `47/134 (35.07%)`（其中旧库死循环重灾区 `pick_cool` 从 `3/21 = 14%` 恢复至 `10/21 = 48%`）。
   - `global_step_140`：`NO_BANK = 85/134 (63.43%)` ｜ `OLD_BANK = 79/134 (58.96%, -4.48 pt)` ｜ 修正后 `83/134 (61.94%)`（`pick_and_place` 在保持跨房间通用 `Task` 原则下达 `15/24 = 62%`，高于 `NO_BANK` 的 `14/24`）。
   - **已验证避开的弯路**：绝不能强逼具身 `D=1 Task` 写绑定厨房/浴室具体家具的窄卡，否则短题面会跨房间误触发（曾使 `S140 pick_and_place` 跌至 `10/24`），更不应为此编写领域硬编码家具词表。
2. **正式验证口径**：`verl` 的 `ray_trainer._validate()` 为 **100% `NO_BANK`（无经验推理）**；具身改造成效最终需在 `248` 用 2 张卡（`CUDA_VISIBLE_DEVICES=0,1`，留 `GPUs 2,3` 备用测试）跑在线训练，对比 `NO_BANK` 验证曲线拍板。
