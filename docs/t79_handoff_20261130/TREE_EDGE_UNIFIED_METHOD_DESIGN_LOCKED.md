# Tree-EDGE 统一方法设计总纲（锁定版 · Single Source of Truth）

> **文档性质**：本项目最高优先级的**方法宪法与防遗忘锚点**。任何后续实验拓展、代码修改、外审沟通、论文撰写或长对话压缩后，**必须首先回读本文件**；凡标注 `LOCKED` 的条款均由项目负责人明确拍板，**未经负责人重新批准严禁擅自推翻或“好心回退”**。  
> **最后锚定时间**：2026-11-29 03:05 CST（已完成三域代码与配置统一化并获外审 `PASS`）  
> **配套交接与支线文档**：
> - 新对话运维与现网交接包：[HANDOFF_01_INFRA_OPS_AND_LIVE_RUNS_20261129.md](file:///C:/Users/12538/.gemini/antigravity/brain/784a78b3-a086-4a51-9c28-5dd09b45468e/HANDOFF_01_INFRA_OPS_AND_LIVE_RUNS_20261129.md)
> - 新对话方法与论文交接包：[HANDOFF_02_UNIFIED_METHOD_EXPERIMENTS_AND_PAPER_STRATEGY_20261129.md](file:///C:/Users/12538/.gemini/antigravity/brain/784a78b3-a086-4a51-9c28-5dd09b45468e/HANDOFF_02_UNIFIED_METHOD_EXPERIMENTS_AND_PAPER_STRATEGY_20261129.md)
> - 三域统一修改清单与外审包：[TREE_EDGE_3DOMAIN_UNIFIED_CHANGE_CHECKLIST_20261129.md](file:///C:/Users/12538/.gemini/antigravity/brain/784a78b3-a086-4a51-9c28-5dd09b45468e/TREE_EDGE_3DOMAIN_UNIFIED_CHANGE_CHECKLIST_20261129.md)
> - Search-QA 追踪清单：[T079_TRACKING_CHECKLIST.md](file:///C:/Users/12538/.gemini/antigravity/brain/784a78b3-a086-4a51-9c28-5dd09b45468e/T079_TRACKING_CHECKLIST.md)
> - Search-QA 机制取证日志：[T079_MECHANISM_ANALYSIS_LOG.md](file:///C:/Users/12538/.gemini/antigravity/brain/784a78b3-a086-4a51-9c28-5dd09b45468e/T079_MECHANISM_ANALYSIS_LOG.md)

---

## 一、统一核心叙事（One Unified Method, Zero Ad-Hoc Stitching）

### 1. 一句话方法主张（Paper Pitch）
> **Tree-EDGE（Semantic Macro-Phase Counterfactual Experience Tree）**将动态演化的双级经验库（Task 经验 + Step/Phase 经验）严格用作**训练期同状态反事实脚手架**：在多轮交互决策的**语义宏观阶段边界（Semantic Macro-Phase Boundary）**处，对**完全相同的环境状态 $s_t$** 同时展开“无经验对照左支 $L$”与“经验干预右支 $R$”，从而在同一棵反事实树上统一实现：
> 1. **精确同状态因果信用归因**（驱动经验库从空库起步的在线反思、UCB 探索、反事实 EMA 效用估计、滞回淘汰与原地替换）；
> 2. **无历史漂移的全阶段同状态自蒸馏（OPSD）与去经验成功轨迹锚定（Success-SFT）**；
> 3. **推理部署期 100% 撤掉经验库与检索器（Strictly Bank-Free）**，零额外推理延迟、零长 Prompt 税。

### 2. 为什么 Search-QA、ALFWorld、WebShop 是完全同一套理论框架？
传统长程 RL 拓展常被迫打补丁（如高熵分叉 UMCTS、人工步距硬编码、局部因果阈值门控、跨方法缝合 GiGPO），导致方法失去统一性。  
Tree-EDGE 的统一抽象极度克制，**只需一个核心概念：语义宏观阶段（Semantic Macro-Phase）**：
- 每个交互任务按**环境原生语义状态转移**自然切分为 $2\text{–}4$ 个宏观阶段（每个阶段内部是 $1\text{–}m$ 个低层动作构成的连贯子任务）：
  - **Search-QA（1–4 轮）**：每个检索轮次即 1 个自然宏观阶段（$m=1$ 的特例，退化为 D1–D3 树）；
  - **WebShop（5–15 步）**：按网页类型自然切分为 3 个页面语义阶段（**搜索页 → 结果页 → 商品详情/下单页**，允许回退改搜）；
  - **ALFWorld（15–50 步）**：按物理里程碑反馈自然切分为 2–4 个物理阶段（**找并拿起目标物 → 加工/开灯 → 放置（→ 第二件搬运）**）。
- 一旦以“语义宏观阶段”作为树分叉节点与经验作用域单位，**条件自然探测、同状态 $L/R$ 反事实分叉（含无经验照常分叉）、自底向上 `subtree_value`、阶段动作序列门控、全阶段均匀权重 OPSD、去经验 Success-SFT、双级经验库在线演化与 Bank-Free 推理**在三大任务域上实现 **100% 算法同构**。

---

## 二、负责人拍板锁死清单（HARD LOCKED — DO NOT OVERRIDE）

> [!CAUTION]
> 以下 **8 条核心规则** 为项目负责人明确拍板锁死的设计边界。无论外部评审或后续优化提出何种“启发式替代方案”，**除非实跑出现明确数学 bug 或硬崩溃，否则严禁私自更改**。

| # | 锁定项 | 负责人拍板规格（不可擅改） | 设计动机与落实保障 |
|---|---|---|---|
| **L1** | **严格推理期零经验（Bank-Free）** | 评测与部署 `inject_memory_in_val = False`，100% 撤掉经验库与检索器，且评测期跳过无用检索 (`skip_experience_retrieval = True`) | 论文核心卖点；所有主表与消融必须严格 Bank-Free 对比 |
| **L2** | **双级经验作用域（Task vs Step）** | **Task 经验（T）服务整条轨迹**（在 D1-R 注入后贯穿整个 episode 的 D1..D4）；**Step 经验（S）服务整个当前宏观 Phase**（在阶段边界检索注入，贯穿该 Phase 全部子步，跨入下一 Phase 时替换为新阶段 S，与 T 组合成 `T + S`） | 解决长程任务中“单步经验视野过窄、跨步断档”问题，且在 $m=1$ 的 Search-QA 上严格退化为原设计 |
| **L3** | **无经验也照常分叉（`allow_noexp_fork = True`）** | 若当前宏观阶段边界未检索到过阈值经验（含冷启动空库期），**照常执行同状态左右分叉**（均无经验），与 Search-QA 保持完全一致 | 统一三大任务域故事叙事；为冷启动提供树内同状态 `noexp_fork_contrasts` 与结构化探索 |
| **L4** | **自然阶段切分，不硬截死 3 阶段 / 8 叶子** | 按任务真实语义边界自然切分（ALFWorld 放开 `max_fork_depth=4, max_leaves_per_question=16` + 递归对称 `leaf_quota`）；2 阶段任务自然 `<= 4` 叶，3 阶段自然 `<= 8` 叶，4 阶段（如 `pick_two`）自然走到 D4 | 不人为阉割复杂任务完整阶段结构；递归对称 `leaf_quota` 数学上杜绝跨子树抢配额 |
| **L5** | **全阶段统一 OPSD，不做选择性跳过 Phase 1** | **`opsd_max_steps_per_phase = 0`（蒸馏完整阶段）**、**`opsd_skip_phase1 = False`**；凡过门控的正救活分叉（`V(R) > V(L)` 且动作序列分歧），无论 D1..D4 均对右支该完整 Phase 执行均匀权重 OPSD（每分叉总权 `1.0`，阶段内 $m$ 步各 `1/m`，配加权分母绝不缩水） | 我们比的是最终正确率而非单步局部形态；Phase 1 第 1 步动作可能平平无奇，但完整 Phase 策略序列承载核心救活信号，且与 Search-QA “有用就蒸馏、没用就不蒸馏”完全一致 |
| **L6** | **动作序列分歧因果门控** | 门控为**当前宏观阶段内的规范化动作序列分歧**：`phase_actions_L != phase_actions_R`（Search-QA $m=1$ 时退化为单步 `a_L != a_R`）。只有真改变阶段行为序列的分叉才进入效用归因、OPSD 与常规对比反思 | 避免多步 Phase 第 1 步碰巧同动作（如都先 `go to microwave 1`）导致误杀真正救命的第 2 步分歧；同时过滤零因果差噪声 |
| **L7** | **ALFWorld/长程题目批次先严格对齐 `batch = 16`** | ALFWorld 先采用 **`train_batch_size = 16`**（2×3090，与 `verl-agent / GiGPO / EDGE` 严格同预算对齐），经验库统计阈值按 `batch = 16` 校准，而非靠堆大 batch 换分 | 对比更严格公允；4 卡资源可灵活拆 `2+2` 并行跑评测/消融/新域 |
| **L8** | **经验库容量放松，靠效用淘汰与替换自然收敛** | `max_task = 200`、`max_step = 200`（不人为卡死小容量硬截断）；演化控制核心放在**反事实 EMA 效用、UCB 探索、滞回淘汰规则与原地 `replace`**，并持续留存完整可读轨迹用于诊断分析 | 经验库后期自然停止增长，极少触顶；重点调准曝光门槛、效用阈值与替换胜率 |

---

## 三、三大任务域统一映射总表（Search-QA / ALFWorld / WebShop）

| 维度 | **Search-QA（主阵地 · 已验证）** | **ALFWorld（具身长程 · Pilot 运行中）** | **WebShop（电商中程 · 新开支线）** |
|---|---|---|---|
| **任务长度与形态** | 最多 4 轮（1–3 次 `<search>` + `<answer>`），短程知识检索 | 最多 50 步（成功常 12–25 步），6 类家务文本具身交互 | 最多 15 步（成功常 5–8 步），搜索→选品→配属性→下单 |
| **宏观阶段定义（Semantic Macro-Phase）** | 每轮决策 = 1 阶段（$m=1$） | 物理里程碑事件切分（2–4 阶段）：<br>P1 找并拿起目标物 → P2 加工/开灯 → P3 放置 → (P4 第二件) | 网页语义类型切分（3 阶段，可含回退重搜）：<br>P1 搜索页（写 Query）→ P2 结果页（选品/翻页/改搜）→ P3 详情页（选属性/核价/下单） |
| **状态边界检测** | 每轮 `<search>` 返回观察后 | 确定性文本反馈前缀 + 目标物校验（`You pick up / heat / cool / clean / move / turn on`，134/134 零漏检） | 确定性页面状态转换（`has_search_bar` / 商品结果列表 / 商品详情页+`buy now` 按钮，100% 精确无歧义） |
| **同状态克隆机制** | 内存深拷贝对话历史与检索结果（`<0.1 ms`） | HTTP 微服务池 `/clone_session`（`alfworld_server.py` + `_FREE_LIBS` 句柄池，实测 **`19.8 ms`**，VMA 零泄漏） | 单例 HTTP 微服务 `/clone_session`（`webshop_server.py` 共享 `SimServer`+Lucene JVM，**O(1) 微秒级**，零重放） |
| **分叉深度与叶子配额** | `max_fork_depth=3`, `max_leaves=8` | `max_fork_depth=4`, `max_leaves=16`（递归对称 `leaf_quota`；2/3 阶段自然 `<=4/8` 叶） | `max_fork_depth=3`（或允许二次回搜到 `4`）, `max_leaves=8`（或 `16` 对称配额，按首轮离线分布定） |
| **无经验分叉** | `allow_noexp_fork = True` | `allow_noexp_fork = True` | `allow_noexp_fork = True` |
| **动作分歧门控** | `normalize(a_L) != normalize(a_R)` | `phase_actions_L != phase_actions_R` | `phase_actions_L != phase_actions_R` |
| **Task / Step 作用域** | T 贯穿整轨；S 作用于当轮 | T 贯穿整轨（D1..D4）；S 贯穿当前物理 Phase | T 贯穿整轨（P1..P3）；S 贯穿当前页面 Phase |
| **OPSD 范围与权重** | 全深度 D1–D3 均匀 `w=1.0`, `coef=0.15` | 全阶段 D1–D4 均匀 `w=1/m` + 加权分母（每叉总权 `1.0`）, `coef=0.15` | 全阶段 P1–P3 均匀 `w=1/m` + 加权分母（每叉总权 `1.0`）, `coef=0.15` |
| **终局奖励与评测** | 严格 EM `∈ {0, 1}`；2 ID + 5 OOD（51,713 题） | 二值通关 `won ∈ {0, 1}`；`valid_seen (140)` & `valid_unseen (134)` | 二值 `Succ (Score==1.0)` + 连续 `Score ∈ [0,1]` 双指标；`500` 题官方 test split |
| **训练模型与基线对齐** | `Qwen2.5-3B / 7B-Instruct` LoRA (`r=64, α=128`) | `Qwen2.5-1.5B`（后续扩 `7B`）LoRA (`r=64, α=128`)，对齐 GRPO/GiGPO/EDGE/GRASP | `Qwen2.5-1.5B`（后续扩 `7B`）LoRA (`r=64, α=128`)，对齐 GRPO/GiGPO/EDGE/GRASP |

---

## 四、四大核心机制精确数学规格（与线上代码 100% 对齐）

### 4.1 条件自然探测 + 同状态反事实阶段树
1. **条件自然探测（Conditional Natural Probing）**：每道训练题先用无经验策略 $\pi_\theta(\cdot \mid h_t)$ 独立采样 `natural_rollouts = 4` 条 Plain 轨迹，统计通过数 $c(x) \in \{0,1,2,3,4\}$：
   - 若 $c(x) = 4$（全对）：跳过建树，直接进入 GRPO + Success-SFT（既省算力，又保留无经验锚定防 Trajectory-History Mismatch）；
   - 若 $c(x) \le 3$：展开同状态反事实阶段树。
2. **对称配额分叉**：节点持有整数 `leaf_quota`，当在阶段边界分叉为 $(L, R)$ 时，配额严格平分给 `q_L = quota // 2` 与 `q_R = quota - q_L`（`quota >= 2` 才允许分叉），保证任何子树都不能饿死兄弟子树。
3. **自底向上子树价值归一化**：
   $$V(v) = \begin{cases} r(v), & v \text{ 为叶节点} \\ \frac{1}{|\mathcal{C}(v)|}\sum_{u \in \mathcal{C}(v)} V(u), & \text{否则} \end{cases}, \qquad \Delta(s_t, e_t) = V(R) - V(L)$$
   保证早结束分支与深展开子树在任意分叉点严格 1:1 等权比较。
4. **因果门控**：仅当当前阶段左右动作序列分歧（`phase_actions_L != phase_actions_R`）时，该分叉才计入经验效用、OPSD 蒸馏与常规反思对比。

### 4.2 双级经验库在线演化（空库起步）
1. **语义过滤 + 相似度带宽 + UCB 效用重排**（底层统一复用本地 `Qwen3-Embedding-0.6B` 服务 `:29700`）：
   - 先过余弦相似度下限（Task / Step 分域标定）并限制与 Top-1 余弦差不超过 `retrieval_sim_bandwidth`（长程取 `0.10`，防止 UCB 跨任务家族劫持），取候选 Top-$K$；
   - 按 UCB 混合分排序注入：
     $$\text{Score}(e, q) = (1 - \alpha)\,\text{sim}(e, q) + \alpha \cdot \left(u_e + c\sqrt{\frac{\ln(1 + N)}{1 + n_e}}\right)$$
     其中 $\alpha = 0.5$，$c = 0.15$。
2. **自适应 EMA 效用更新**（每 `5` 步）：
   $$\beta_{\text{eff}} = \beta \cdot \min\!\Big(1,\, \frac{n_w}{n_{\text{full}}}\Big), \qquad u_e \leftarrow (1 - \beta_{\text{eff}})\,u_e + \beta_{\text{eff}}\,\bar{\Delta}_w$$
   （Search `n_full=20`，ALFWorld/长程 `n_full=8`；$\beta = 0.15$）。
3. **滞回双保险硬淘汰 + 原地替换（Replace）**：
   - 保护期外（`step - created_at > protect_steps`）且累计曝光 $n_e \ge n_{\min}$ 触发 `OR` 淘汰：
     $$(u_e \le \tau_{\text{evict}}) \;\lor\; (\text{consecutive\_neg\_windows} \ge 4 \;\land\; u_e < 0.0)$$
   - `replace` 曝光门槛统一透传 `replace_min_exposures = eviction_min_exposures`（P0-8 已闭环）；若试图替换保护期内规则，自动保旧并将新规则安全降级为 `add`。
4. **双节分层反思器（Reflector v3，每 `5` 步单次调用）**：
   - **Section A（反事实对比）**：按深度分桶不重题抽样树内 `positive_rescue`、`interference`、`noexp_fork_contrasts`；
   - **Section B（冷启动零成功诊断，长程专用）**：当某任务家族窗口内自然+树通过率为 `0%` 时，优先预留 `zero_success_quota = 3` 个名额做失败归因；一旦该家族破零，自动退火归零让位给 Section A；
   - **强卫生后处理**：去具体实体/商品 ID 编号（如 `apple 1 -> apple`、`b07xxx` 剥离），但保留语义数量/设备词（如 `2 pillows`、`microwave`、`desklamp`）；拦截跨域语法标签泄漏（禁止 ALFWorld/WebShop 出现 `<search>/<answer>`）。

### 4.3 三路联合策略优化（Tree-GRPO + 全阶段 OPSD + Success-SFT + WSD）
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{GRPO}}(\theta) + \beta_{\text{KL}}\,\mathbb{D}_{\text{KL}}^{\text{low-var}}[\pi_\theta \| \pi_{\text{ref}}] + \lambda_{\text{KD}}\,\mathcal{L}_{\text{OPSD}}(\theta) + \lambda_{\text{SFT}}\,\mathcal{L}_{\text{SFT}}(\theta)$$
1. **Tree-GRPO**：自然轨与树叶按题内组相对优势计算，严格按各自生成时的真实 Prompt 算重要性采样比；`low_var_kl`（`0.001`，`[-20, 20]` 截断）+ `invalid_action_penalty`（Search `0.05` / 长程 `0.1`）；开 `dedup_shared_prefix = True`（`node_mixed`, `consolidate_kd_first_mb = True`）避免共享前缀重复反传。
2. **全阶段精确 `(K+1)`-bucket 反向 KL OPSD（`coef = 0.15`, `top_k = 20`, `token_kl_clip = 2.0`）**：
   - 仅对过门控的正救活分叉（`V(R) > V(L)` 且 `phase_actions_L != phase_actions_R`）构造同状态配对：教师带本阶段经验（detach）、学生撤掉经验；
   - 阶段内 $m$ 个有效步每步权 $w_j = 1/m$（每分叉总权 `1.0`），并采用 **P0-4a 加权有效 token 分母**：
     $$\mathcal{L}_{\text{OPSD}} = \frac{\sum_{j,t} w_j \cdot \mathbb{1}_{j,t}\cdot \mathrm{clip}\!\big(D_{\text{KL}}^{(K+1)}(p_S \| p_T), 2.0\big)}{\max\big(\sum_{j,t} w_j \cdot \mathbb{1}_{j,t},\; 10^{-6}\big)}$$
     保证跨 microbatch、跨 GPU 分布式聚合时零 $m\times$ 梯度缩水。
3. **Success-SFT（`coef = 0.05`, `experience_only = False`）**：收集全部自然成功与树救活成功轨迹，剥离经验提示段并掩码经验套话 token，叠加**题目难度加权**与长程**轨长归一化（`sft_length_normalize = True`）**。
4. **WSD 学习率调度 + LoRA**：`LoRA r=64, α=128`（全 7 个线性层，`fp32` adapter + `bf16` base + `Liger` + `response_only_logits`），WSD（`10%` 升温 / `60%` 平台 / `30%` 余弦退火至 `0.2×`）。

### 4.4 已血泪排完的工程硬坑与安全铁律
1. **248 机器绝对安全铁律**：GPU 7 硬件故障，**任何时候严禁在 `248` 上运行 `nvidia-smi`、`pynvml` 或任何 NVML 探针**；独立 vLLM 进程必须满足三护栏：① `import verl` 先于 `import vllm`（设 `VERL_MAX_NVML_DEVICES=7`）；② `VLLM_ENABLE_V1_MULTIPROCESSING=0`；③ `PATH` 与 `CC` 指向 conda `gcc`（`248` 无系统 `/usr/bin/gcc`）。
2. **`31` 机器安全铁律**：单次 SSH 必加 `-o ClearAllForwardings=yes`；仅动 `GPU 2`，严禁碰 `GPU 0/1/3`。
3. **NoShard LoRA 保存**：启用 `T79_NO_SHARD_FLAT_LORA=1` 时，必须配置 `actor_rollout_ref.actor.checkpoint.contents='[lora_adapter]'`，否则保存检查点必炸。
4. **Ray Socket 107B 路径上限**：`RAY_TMPDIR` 必须使用短哈希路径（如 `/dev/shm/alf-${RUN_HASH}`），防长 `RUN_NAME` 触发 `AF_UNIX path too long`。
5. **代码仓与环境强隔离**：绝不修改已验证的 `tree-edge-t79-perf` 与 `tree-edge` 环境；ALFWorld 独立在 `tree-edge-alfworld-phase` + `tree-edge-alfworld`；WebShop 独立支线建在 `tree-edge-webshop-phase` + `webshop-server` 微服务。

---

## 五、三域精确参数标定总表（2026-11-29 统一终版 · 外审 PASS）

| 参数 | Search-QA（`31` 统一重启版） | ALFWorld（`248` 统一代码基线） | WebShop（`251` 统一代码基线） |
|---|---:|---:|---:|
| `train_batch_size` | `256` | **`16`** | **`16`**（`val_batch_size=128` 固定 `0..127`） |
| `max_steps / history_length` | `4 / 4` | `50 / 2` | **`15 / 2`** |
| `max_prompt / max_response` | `5000 / 700` | `2048 / 512` | **`3072 / 512`**（实测 `max=2597`，0% 截断） |
| `lr` (WSD 10/60/30→0.2×) | **`1.5e-5`** | **`1.5e-5`** | **`1.5e-5`** |
| `kl_loss_coef` / `invalid_penalty` | `0.001` / **`0.1`** | `0.001` / **`0.1`** | `0.001` / **`0.1`** |
| `natural_rollouts / max_trigger` | `4 / 3` | `4 / 3` | `4 / 3` |
| `max_fork_depth / max_leaves` | `3 / <=8` | `4 / 16` | `4 / 16` |
| `allow_noexp_fork` | `True` | `True` | `True` |
| `sim_threshold` (Task / Step) | **`0.40 / 0.30`** *(模态校准)* | **`0.40 / 0.40`** *(现跑 1.5B 豁免 `0.45/0.45`)* | **`0.40 / 0.40`** *(现跑 1.5B 豁免 `0.45/0.40`)* |
| `top_k` / `inject_k` (T, S) | **`6,6` / `1,1`** | **`6,6` / `1,1`** | **`6,6` / `1,1`** |
| `retrieval_sim_bandwidth` | **已全仓删除** | **已全仓删除** *(现跑 1.5B 豁免 `0.10`)* | **已全仓删除** *(现跑 1.5B 豁免 `0.10`)* |
| `retrieval_alpha / ucb_c` | `0.5 / 0.15` | `0.5 / 0.15` | `0.5 / 0.15` |
| `max_new` (Task + Step) | **`2 + 4`** *(`batch=256`)* | **`1 + 2`** *(`batch=16`)* | **`1 + 2`** *(`batch=16`)* |
| `eviction_min_exp / ema_min_full` | **`10 / 10`** | **`10 / 10`** | **`10 / 10`** |
| `eviction_u_th / neg_w / protect` | **`-0.05 / 4 / 20` (`or`)** | **`-0.05 / 4 / 20` (`or`)** | **`-0.05 / 4 / 20` (`or`)** |
| `max_task / max_step` | `200 / 200` | `200 / 200` | `200 / 200` |
| `opsd coef / max_steps / skip_p1` | `0.15 / 0 / False` *(均匀 `1.0`，分母三域恒等)* | `0.15 / 0 / False` | `0.15 / 0 / False`（`opsd_min_delta=0.10`, `r_max>=0.999`） |
| `sft coef / len_norm / diff_w` | `0.05` / **`True`** / `True` | `0.05` / **`True`** / `True` | `0.05` / **`True`** / `True`（`sft_reward>=0.999`） |
| **主奖励与反思器选样** | 二值 EM；D1–D3 深度分桶 | 二值 `won`；自然阶段分桶（`zero_success_quota=0`） | 凸奖励 `0.5*s + 0.5*1[won]`；自然阶段分桶（`zero_success_quota=0`） |

---

## 六、当前实跑基线快照（2026-11-27 21:58 CST）

1. **Search-QA 3B (`248`) — ✅ 全部 7 基准 51,713 题圆满封盘（GPUs `0,1` 已释放）**：
   - **7 基准严格 Bank-Free Macro 均分 = `0.3947`**（领先 Search-R1 3B-Instruct GRPO `0.365` 达 **`+2.97 pt`**，领先 PPO `0.327` 达 **`+6.77 pt`**，6/7 基准胜出）：
     - ID：`NQ 0.4562 (+4.72)`、`HotpotQA 0.4039 (+5.89)`（11,015 题 `strict_em = 0.4211`, `+5.21 pt` vs T078）；
     - OOD（40,698 题）：`TriviaQA 0.6093 (+5.73)`、`PopQA 0.4215 (+1.65)`、`2Wiki 0.4033 (+3.43)`、`Musique 0.1651 (+1.11)`、`Bamboogle 0.3040 (-1.60, 仅差 2 题)`。
2. **Search-QA 7B (`31 GPU 2`)**：
   - S50 已打到 `strict_em = 0.4195`，稳健推进中（已改为 12 小时轻量巡检 `task-11665`）。
3. **ALFWorld Phase-Tree 1.5B 150 步正式实验（`248 GPUs 2,3`）**：
   - Step 0 `valid_unseen (134)` 裸模型基线已归档：`0.067`（`pick 23.1%` / `heat 6.1%` / `clean 4.5%` / `cool/look/pick2 0%`）。
   - 全部三条腿离线验证均已绿灯通过（4 轮真实反思 + 150 步平衡；274 题融合分桶 `General + Scope` 串台 `41.7%→0.0%`、净收益 `4.2×`；36 题 GPU 教师救活 `0/36→4/36` 在 `heat/cool/clean` 直接破零；三路 LoRA 梯度 `kd_to_pg=0.442 / sft_to_pg=0.348`、Top-20 覆盖 `98.6%–99.1%`）。
   - 150 步正式实验已于 `21:35` 上线（`PGID=2308289`, W&B `sy6z48hd`, 目录 `alfworld-phase-tree-1.5b-formal-150s-2x3090-248-20261127`），合入里程碑去重、`General+Scope` 分桶（`step_sim=0.50`）、CUDA Graphs（`20.6m/step`）、`max_prompt=2048`、`val_before_train=False`、`GRADIENT_DIAGNOSTIC_STEPS=1,6,7,10,15,20,30,50,100,150`。
4. **WebShop 电商支线（2026-11-28 外审全修后正式上线 `248 GPUs 0,1`）**：
   - 128 题 1.5B 零样本摸底 + 两轮 16 题零 mock 离线 Phase-Tree 实测归档：`Avg task_score = 0.2540`、`Exact Succ = 7.03%`、`Bought = 37.5%`、`prompt max = 2597 < 3072`、`/clone_batch = 0.15–0.18 ms`、GRPO 活跃题率连续 `87.5%` vs 二元 `25.0%`、Step-0 `sft>=0.999` 每步已有 5–6 条零次品 SFT 叶。
   - **外审最终定案（Decisions 1–4 全锁 + P0-1..3 / P1-1..7 / P2-1..4 全修）**：`max_fork_depth=4, max_leaves=16` + **凸奖励 `webshop_reward_mode=convex` (`0.5*task_score + 0.5*1[won]`)** + `sft_reward_threshold=0.999` + `opsd_min_delta=0.10` / `opsd_min_right_value=0.999`（按 `r_max` 判定）+ 整 5 倍数演化参数（`min_exp=10, ema_min_full=10, protect=20`）+ 统一自然阶段反思器（保留真实 `depth` 桶、无 Section B）+ `VLLM_CACHE_ROOT` / Ray `:8266` / `~/.edge_reflector.env` 完全隔离。
   - 独立隔离仓 `248:/home/zehao/echo-collab/T079/tree-edge-webshop-phase` + 4 端口 `webshop_server_v2` 池（`29671–29674`），即将完成全量单测并正式在 `248 GPUs 0,1` 启动 150 步训练。

---

## 七、待观察与待测清单（Watchlist · 2026-11-29 交接精简版）

> 原则：**提前建立预期、只观察不盲动**；仅在实测明确触及红线或空卡消融阶段再介入。已验证落地的项直接划掉结案，保持台账清爽。

### 7.1 当前保留观察项（交由新对话继承，共 3 条）

| # | 状态 | 观察 / 结项项 | 核心预期与判断依据 | 决策边界（何时动 / 何时不动） |
|---|---|---|---|---|
| **W1** | 🟡 被动观察 | **长程 OPSD 梯度动力学与多叉稳定性** | ALFWorld S61 已有 `54` 条 KD 行（`4,316 tok`），WebShop S59 有 `7` 条（`981 tok`）；继续在 S60/S100/S150 顺带看 `grad/kd_to_pg` 与 `grad/pg_kd_cosine` | 余弦为正/曲线稳涨就**完全不动**；仅当 S100+ 持续 `cos < -0.10` 且拖慢验证分，才在后续消融考虑干预 |
| **W3** | 🟡 重点观察 | **WebShop 中后期经验新陈代谢与 `step_S` 换血** | `max_new`（闭域 `1T+2S` / Search `2T+4S`）已锁死且安全带已全仓删除；现网 `251` WebShop S55–S59 出现 `new_rule_exposure_share=0` 且 `step_S` 略负，需在 S60 落盘后盲读原文确认是正常批次抖动还是旧规则老化待淘汰 | 先盲读 S60 经验库与 `audit_samples` 原文，确认 `neg_w=4` 慢杀与 `replace` 是否正常触发清洗，**不贸然停跑** |
| **W9** | 🔵 结项必做 | **中后期 `Score-SR` 剪刀差、论文算力账与三域终测** | ① S60–S100 盯 ALFWorld 是否遇平台期、WebShop `Score-SR` 剪刀差（S50 `72.6% vs 37.5%`）能否加速收口；<br>② 论文算力账：**前缀复用率**（`1 - dedup/prepacked_unique_nodes / dedup/expanded_rows`）+ 等 Token / GPU-Hour 曲线；<br>③ 结项终测：WebShop 跑官方 **500 题**、ALFWorld 跑 **`valid_seen (140) + valid_unseen (134)`** + Bank-Free 推理效率统计、Search-QA 7B 跑 **7 基准 51,713 题** | 中后期**绝不提前打断在跑 1.5B**；仅当 WebShop S100 后仍存在 `Score - SR > 25 pt` 且 `SR` 停滞时，再在 7B 或消融阶段研究 |

### 7.2 已实证结案项（Closed ✅）

| # | 结案项 | 实证与落地结论 |
|---|---|---|
| ~~**W2**~~ | ~~`1+1` vs `2+2` 经验注入条数补测~~ | ✅ **已结案（2026-11-29）**：逐条盲读旧 Search-QA `2+3`（3B S200 & 7B S105）证实 `#2/#3` 大量离题或自相矛盾；三域已全面统一锁死 **`1+1`**（对齐 GRASP `1+1` 与 EDGE `k=1`），Search-QA 7B 已按 `1+1` 重启 |
| ~~**W4**~~ | ~~反思器自然阶段分桶简化~~ | ✅ **已结案**：`preserve_depth_buckets=True` + 解耦纯失败按真实深度补齐（`P0-A/B`）已双域统一上线；2026-11-28 19:35 补修纯失败样本误读自然轨迹步数（`depth=50/8`）为真实分叉阶段深度（`tree.audits` / 兜底 `1`），不重启线上训练，双仓回归单测 11/11 全绿 |
| ~~**W5**~~ | ~~ALFWorld 单步耗时优化~~ | ✅ **已结案**：`248` 4×3090 + 16 端口 `/step_batch` + `P2-1` 已将单步从 `20.6–24.7m` 压到 **`11–12.5m/step`**（提速近 2×） |
| ~~**W6**~~ | ~~WebShop 支线落地与奖励/阈值校准~~ | ✅ **已结案**：凸奖励 `0.5s+0.5w` + `step_sim=0.40` 精准校准（`search_results` 37.5%→90.0%、`general` 串台 0%）已于 `251` 干净启动 |
| ~~**W7**~~ | ~~WebShop D4/D5 占比与树深优雅性~~ | ✅ **已结案**：S15–S27 实测模型成熟后 `D4` 自动收缩到 `0–8`、`93.9%` 满分胜在 `≤3` 阶段；论文统一以总叶预算 $L_{\max}$ + 对称配额表述 |
| ~~**W8**~~ | ~~WebShop SFT 梯度力度~~ | ✅ **SFT 已结案**：`sft_to_pg` 从 S6 `0.846` 自然回落至 S10 `0.311 (cos=+0.483)`、S20 `0.178 (cos=+0.524)`，确认 `sft.coef=0.05` 极健康无需调低（OPSD 部分并入 `W1` 持续观察） |


