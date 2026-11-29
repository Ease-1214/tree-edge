# 交接文档 02：Tree-EDGE 统一方法、今日深度审计定案、离线探针方案与后续路线（2026-11-29 15:20 更新版）

> **文档角色**：面向新对话的**方法论、今日源码对标审计实锤结论、离线梯度探针设计与后续实验/写作路线总交接包**（配套服务器拓扑、安全红线与现网进度见 [HANDOFF_01_INFRA_OPS_AND_LIVE_RUNS_20261129_1520.md](file:///C:/Users/12538/.gemini/antigravity/brain/eaf195f4-5259-4433-b689-4e1c28873cf1/HANDOFF_01_INFRA_OPS_AND_LIVE_RUNS_20261129_1520.md)）。  
> **更新时间**：2026-11-29 15:20 CST  
> **核心原则**：本文档明确区分 **① 已锁定/已排雷不改项**、**② 今日实锤待探针验真的 2 个核心问题**、**③ 尚未拍板的排期项**；新对话严禁把已排雷模块重新翻案，也严禁在探针出结果前擅自改动线上代码。

---

## 一、Tree-EDGE 统一方法定稿（One Unified Method）

### 1. 一句话核心主张（Paper Pitch）
> **Tree-EDGE（Semantic Macro-Phase Counterfactual Experience Tree）** 将在线共演化的双级经验库（Task 经验 + Step/Phase 经验）严格用作**训练期同状态反事实脚手架**：在多轮交互决策的**语义宏观阶段边界（Semantic Macro-Phase Boundary）**处，对**完全相同的环境状态 $s_t$** 同时展开“无经验对照左支 $L$”与“经验干预右支 $R$”，在同一棵反事实树上统一完成：
> 1. **精确同状态反事实信用归因**（驱动空库起步的在线反思、UCB 探索、反事实 EMA 效用估计、滞回淘汰与原地替换）；
> 2. **同状态自蒸馏（OPSD）+ 难度与长度双归一化去经验成功锚定（Success-SFT）**；
> 3. **部署期 100% Bank-Free（Strictly Bank-Free Inference）**，推理零检索延迟、零长 Prompt 税。

### 2. 三大核心支柱（也是后续单域消融的 3 个主轴）
1. **Pillar 1 — Tree（同状态语义宏观阶段反事实树）**：`natural_rollouts=4`, `max_trigger_pass=3`, `allow_noexp_fork=True`；阶段边界：Search-QA 每轮 $m=1$（`max_fork_depth=3, <=8`）、ALFWorld 物理里程碑 `pick/process/place`（`max_fork_depth=4, <=16`）、WebShop 网页语义页转换（`max_fork_depth=4, <=16`）。
2. **Pillar 2 — OPSD（同状态 Teacher-TopK 反向 KL 自蒸馏，`coef=0.15`）**：精确 `(K+1)`-bucket 反向 KL（`top_k=20`, `token_kl_clip=2.0`），教师带本阶段经验（detach）、学生撤掉经验。*(⚠️ ALFWorld 阶段蒸馏步数窗口与 `R > L` 门控见下文第三节实锤问题 #1，待离线探针定案！)*
3. **Pillar 3 — Success-SFT（去经验、难度加权 + 长度归一化，`coef=0.05`）**：覆盖自然成功轨与树救活成功轨（`experience_only=False`），剥离经验提示段并掩码 `<think>` 自指套话；单条获胜叶子权重 $\frac{1 - \hat{p}(q)}{k_{\text{win}}(q) \cdot \max(1, |\ell_{\text{valid}}|)}$（`4/4` 全对题保持权重 `0` 防熵崩塌）。

### 3. 完整统一目标函数
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{GRPO}}(\theta) + 0.001\,\mathbb{D}_{\text{KL}}^{\text{low-var}}[\pi_\theta \| \pi_{\text{ref}}] + 0.15\,\mathcal{L}_{\text{OPSD}}(\theta) + 0.05\,\mathcal{L}_{\text{SFT}}(\theta)$$

---

## 二、三域参数定稿总表（含今日 WebShop 二值化更新）

### 2.1 三域 100% 统一参数（LOCKED）

| 参数 | 统一值 | 实证与决策依据 |
|---|---|---|
| 注入条数 (`task_inject_k / step_inject_k`) | **`1 + 1`** | 盲读旧 Search-QA `2+3` 发现 `#2/#3` 离题冲突；统一 `1+1` 对齐 GRASP。 |
| 语义候选池 (`top_k / task_top_k / step_top_k`) | **`6`** | 对齐 EDGE 默认，防低相关长尾混入 UCB。 |
| 检索重排 (`retrieval_alpha / retrieval_ucb_c`) | **`0.5 / 0.15`** | **已全仓删除 `retrieval_sim_bandwidth` 安全带**（三域实测 Top-1 翻转 `<1%`）。 |
| 反事实 EMA (`interval / beta / min_full_samples`) | **`5 / 0.15 / 10`** | 三域统一。 |
| 淘汰门槛 (`protect / neg_w / u_th / min_exp / logic / max_cap`) | **`20 / 4 / -0.05 / 10 / or / 200`** | **已实测确认全部有用无害**：`-0.05` 在 ALFWorld 承担 16 次急刹淘汰，`neg_w=4` 在 Search-QA 承担 84% 慢杀淘汰，`max_cap=200` 作无害安全网。 |
| 损失系数 (`kd / sft / kl / token_kl_clip / teacher_topk`) | **`0.15 / 0.05 / 0.001 / 2.0 / 20`** | 三域一致（`sft_length_normalize=True`, `sft_difficulty_weighting=True`）。 |
| 优化与 LoRA (`lr / schedule / warmup / decay / min_lr / LoRA`) | **`1.5e-5 / wsd / 0.1 / 0.3 / 0.2 / r64 a128`** | 全线统一 `1.5e-5`。*(每步更新次数见下文第三节情况 A 评估)* |
| 无效动作惩罚 / 自然探针 | **`0.1` / `4 / 3 / True`** | 三域一致。 |

### 2.2 领域协议差异（已更新 WebShop 为严格二值 `binary`）

| 参数 | Search-QA | ALFWorld | WebShop | 说明 |
|---|---|---|---|---|
| **相似度门槛 (`T / S`)** | **`0.40 / 0.30`** | **`0.40 / 0.40`** *(在跑 1.5B 豁免 `0.45/0.45`)* | **`0.40 / 0.40`** *(今日新跑二值版已严格落齐)* | Query-Modality Calibration：`31` S10 实测验证 `0.40/0.30` 随库增长自收敛。 |
| **反思器产出 (`max_new T+S`)** | **`2T + 4S`** | **`1T + 2S`**（已补防重复提示词） | **`1T + 2S`**（已改二值+回退+防串页+防重复） | 按单窗题量（256 vs 16）防库冗余。 |
| **奖励模式** | 二值 `{0,1}` | 二值 `{0,1}` | **二值 `{0,1}`**（今日由连续分切换为 `webshop_reward_mode=binary`，`sft_thresh=0, opsd_delta=0, opsd_rval=0`） | 经核对 `verl-agent` `envs.py` L47–54，GRASP / GiGPO / SKILLRL 全部使用严格二值 `10/0` (`won`) 奖励，彻底对齐社区。 |
| **环境协议** (`batch / steps / max_turns / hist / val_temp`) | `256 / 200 / 4 / 4 / 0.0` | `16 / 150 / 50 / 2 / 0.4` | `16 / 150 / 15 / 2 / 0.4` | 严格遵循 Search-R1 与 verl-agent / GRASP 协议。 |

---

## 三、今日（2026-11-29）全链路源码对标审计实锤结论（重点继承！）

今日对标同仓原版 `verl-agent` / `GiGPO` / 舍友 `GRASP`（原 PDF 见下文 + 同仓 `examples/grpo_trainer/run_*_edge.sh`）逐行审读全部 14 个核心源码文件并用 `248/251/31` 真机日志交叉验证，**去伪存真后最终定案如下**：

### 🔴 实锤问题 #1（ALFWorld 专属 · 最严重）：OPSD 长尾蒸馏 + `R > L` 下游噪声门控
对 `248` 全程 S1–S126 落盘轨迹（`tree-private/alfworld-trajs-step*.json`）重构全部 **750 个真实过门控分叉**，实测：
1. **OPSD 长尾死循环污染**：
   - `core.py` L307 + `opsd_max_steps_per_phase=0` 在失败左支 `L` 上不限步数跑完整个阶段；因 `L` 往往到不了下一里程碑直接卡死到第 50 步超时，导致 `248` 每个过门控分叉平均跑 **`24.39` 步 OPSD**（`p50=23, p90=50`；对比右分支 `R` 均值 `10.0, p50=6`，Search-QA `1.0`，WebShop `1.5~4.0`）。
   - 全程 **`64.4%`（`11,533 / 17,903` 行）** 的 KD 行都落在 `step > len(R)` 的死循环长尾巴上，直接导致 `248` `diagnostics/gradient-step50.json` 与 `gradient-step100.json` 中 **`cos(g_KD, g_PG)` 掉成负值（`-0.052` / `-0.016`）**！
   - **用户提出的无参截断方案：`m_kd = min(len(L_phase), len(R_phase))`**（`core.py` L178–179 已有 `left_phase_len/right_phase_len`）：直接砍掉 `64.4%` 长尾噪声，均值降至 `8.68` 步（`p50=5`），且按深度自适应（D1 `5` / D2 `3` / D3 `6` / D4 `9`）、`0%` 漏掉首次分叉（而固定 `fixed_3` 会漏掉 `4.6%` 尚未分叉的 fork）。唯一边界：`22.8%` 的 `R` 本身也会绕弯 `>15` 步（多在 `pick_two`/D3–D4），是否加封顶 `min(L, R, K)` 交给**离线梯度探针**实测决定。
2. **新挖出的 `R > L` 下游噪声门控 Bug（`9.6%–15.6%`）**：
   - 750 个过门控分叉全部分类：
     - `1_L_failed`（`L` 根本没到下一里程碑，`R` 真救活）：**405/750 (`54.0%`)** ✅
     - `2_R_faster`（两边都到里程碑且 `R < L`）：**203/750 (`27.1%`)** ✅
     - `3_equal_len`（步数相等、路径不同且 `R` 胜率高）：**25/750 (`3.3%`)** ✅
     - **`4a_same_obs_R_slower`（两边到达完全一模一样的终点状态，但 `R > L`）**：**72/750 (`9.6%`)** ❌ **纯下游噪声！**（如 S124 `L` 2 步拿到 `tomato 2` vs `R` 瞎逛 12 步拿到同一番茄；S123 `L` 6 步拿到 `spoon 1` vs `R` 鬼打墙 29 步拿到同一勺子，仅因下游随机 `2/3 vs 1/3` 就让慢 `R` 蒸馏快 `L`！）
     - **`4b_diff_obs_R_slower`（不同里程碑且 `R > L`）**：**45/750 (`6.0%`)** ❌ 多为噪声
   - **方法根基稳固（84.4% 真救活/提速）**，只需在 `core.py` 门控补一条守卫（`l_reached_milestone and len(R) > len(L)` 拒绝蒸馏），具体增益一并交由离线梯度探针验证。

### 🟡 实锤待排期优化 #2：每步更新次数与“情况 A”（取消 `dedup_max_minibatches` + `batch=512`）
- **精确对账室友基线（`examples/grpo_trainer/run_*_edge.sh`，`GROUP_SIZE=8` 即 4 有经验 + 4 无经验，全参 `lr=1e-6`）**：
  - 室友 Search-QA：`256×8=2,048` 轨 ≈ `5,120` 行 ÷ `256` ≈ **`20 次/步`**（我方树展开 `2,074` 轨 = `5,415` 行，几乎相同）；
  - 室友 ALFWorld：`16×8=128` 轨 ≈ `3,840` 行 ÷ `256` ≈ **`15 次/步`**（我方 `~150` 轨 = `4,599` 行）；
  - 室友 WebShop：`16×8=128` 轨 ≈ `768–1,280` 行 ÷ `64` ≈ **`12–20 次/步`**（我方二值前期 `~260` 轨 = `3,054` 行）。
- **核心共识**：
  1. 我方 LoRA（`r=64, α=128, lr=1.5e-5`）学习率比全参高 15× 且 KD 因 `consolidate_kd_first_mb=True` 仅在 `MB 0` 更新，因此**更新次数确实应小于全参的 15~20 次，甜点区间在 `6 ~ 12` 次/步**（若直接 `batch=256, max_mb=0` 飙到 `19~28` 次会冲爆 LoRA 并把 MB-0 KD 稀释 3×）。
  2. 但 ALFWorld 现网 `max_mb=6`（150 步共 900 次，`ppo_kl=0.0005, clipfrac=0.5%, ent=0.894`，S120 还在猛涨 `67.2%`）卡在甜点底边、确实偏保守。
  3. **用户提出的“情况 A”（`dedup_max_minibatches=0` + `dedup_expanded_batch_size=512`）实测非常干净**：
     - Search-QA：**`11.3~11.9` 次/步**（`10~14`）；
     - ALFWorld：**`9.86` 次/步**（`6~14`，150 步 `900 → ~1,480` 次 `+65%`）；
     - WebShop：前期 **`6~7` 次/步**（等 `251` 到 S20/S50 看后期行数是否掉到 `<1,500` 再决定 WebShop 用 `512` 还是 `256`）。
     - 唯一注意：ALFWorld MB-0 KD 占比从 `1/6 (16.7%)` 降至 `1/10 (10.0%)`，必要时可微调 `kd_coef`（如 `0.15 → 0.20`）补平。

### ✅ 已彻底排雷、确认不改的清单（新对话严禁重复翻案！）
- **`4/4` 全对题 SFT = 0（`sft_difficulty_weighting=True`）**：已核实撤回“加 0.25”的提议——`248` 简单题（`pick/clean/heat`）在 `4/4=0` 下稳在 **100% 未遗忘**，且 GRASP Table 3 的 `w/o L_P` 是砍掉全部 Plain SFT（含 `1/4..3/4`），并非单砍 `4/4`；保持 `4/4=0` 防熵崩塌。
- **阶段里程碑检测 `detect_phase_milestone`**（`alfworld_phase_runner.py` L196–233）：具备目标物体匹配 + `pick_two` 目标容器匹配 + 实例去重三重护卫，逻辑严谨，不改。
- **9 大核心底层模块**（去重 PG、OPSD `(K+1)`-bucket KL、SFT 去经验重拼、LoRA↔vLLM 同步 `0.004–0.006`、Ref KL `disable_adapter`、WSD step 频率、`balance_batch`、`AlfredDemangler(shuffle=False)`、`prompt_length/clip_ratio=0%`）：全部逐行验真 100% 干净（仅剩 1 处极小细节：train 历史开头多 `\n` 评测没有，后续顺手清理）。

---

## 四、`248` S150 后立即执行的离线 GPU 梯度探针规范（已纳入计划）

> **触发条件**：`248` 跑完 S150（预计今日 ~18:45）释放 GPUs 0–3 后，在空闲 GPU 0 上运行（**依然严禁 `nvidia-smi` / `pynvml`**，耗时约 3 分钟，不改动任何在跑实验）。

1. **固定模型与真实数据**：加载冻结的 `248` `global_step_100` 与 `global_step_150` 两套 LoRA adapter + `tree-private/alfworld-trajs-step*.json`（S95–S125 共 ~100 个真实过门控 fork）+ 对应 `tree_state.json` 经验原文，按训练原版 prompt 模板与 `tree_topk_loss(top_k=20, clip=2.0)` 精确算 LoRA 参数梯度。
2. **两组对照实验**：
   - **实验 A（OPSD 截断窗口）**：
     - 5 窗口对比：`all (现网)` vs **`match_R (min(L, R))`** vs `match_R_capK (K=6, 8, 10)` vs `fixed_3` vs `root_1`；
     - 5 步数段切片独立求梯度：第 `1` 步 / 第 `2~3` 步 / 第 `4~6` 步 / 第 `7~10` 步 / 第 `>min(L, R)` 步（长尾巴），另按 `R<=10` vs `R>15` 分层。
   - **实验 B（`R > L` 噪声门控）**：把 `1_L_failed`、`2_R_faster`、`4a_same_obs_R_slower`、`4b_diff_obs_R_slower` 四类分叉独立算梯度方向，检验剔除 `4a/4b` 后的净提升。
3. **4 个硬核验真指标**：
   - **`cos(g_KD, g_SFT_oracle)`**（同一批题**无经验真实做对轨迹**的 SFT 梯度，黄金方向标准）；
   - **`cos(g_KD, g_PG)`**（直接对标现网 S50 `-0.052` / S100 `-0.016`）；
   - **单 fork 梯度信噪比（leave-one-out cosine / SNR）**；
   - **各步数段 Teacher-Student Top-K KL 分布**。

---

## 五、竞品基准与后续统一排期

### 5.1 关键竞品参考（严格 Bank-Free）
- **舍友 GRASP**（原 PDF：`C:\Users\12538\.gemini\antigravity\brain\784a78b3-a086-4a51-9c28-5dd09b45468e\.user_uploaded\media_1795431894174_80a3cab2.pdf`）：
  - ALFWorld：`1.5B = 80.3 ± 4.3%`；`7B = 90.9 ± 1.6%`（vs GRPO `72.8 / 77.6`, SKILLRL `73.8 / 87.8`, Skill-SD `74.3 / 85.7`）。
  - WebShop：`1.5B = Score 81.3 ± 3.7 / Succ 67.4 ± 4.5%`；`7B = Score 89.2 ± 2.1 / Succ 82.3 ± 4.3%`（vs SKILLRL `76.9/61.2`, `85.7/75.3`; Skill-SD `76.3/64.2`, `86.4/76.0`）。
  - Search-QA 7B（51,713 题 micro-EM）：**`47.8%`**（vs SKILLRL `46.8%`, EvolveR `45.8%`, ZeroSearch `45.2%`, Search-R1 `42.9%`）。
- **我方已出成绩**：
  - Search-QA 3B S200（旧 T079-v2）7 基准 Macro EM **`39.47%`**（胜 Search-R1 3B GRPO `36.5%` **`+2.97 pt`**）；
  - WebShop 1.5B 连续版 S150 官方 500 题：**Score `83.78%`（超 GRASP `+2.48 pt`） / SR `64.60%`**（新版二值统一版在跑中）。

### 5.2 后续执行顺序（用户要求：**先把所有待做实验汇总清楚再统一安排时间**）
1. **当前进行中（不动）**：`248` ALFWorld 1.5B（S130→S150，~3.5h）、`251` WebShop 1.5B 二值版（S6→S20→S150）、`31` Search-QA 7B 统一版（S12→S30→S50→S200）。
2. **`248` S150 完训后（不改代码，先出全套证据）**：
   - ① 官方全量 Bank-Free 终测（`valid_seen 140 + valid_unseen 134` + 推理效率）；
   - ② **3 分钟离线 GPU 梯度探针**（实验 A + 实验 B）；
   - ③ **反向挑刺 S150 复盘**（假设存在未知隐患，重点查 S120–S150 WSD 衰减期走势、`pick2` 残余失败聚类）。
3. **汇总定排期（由用户统一拍板时间后再执行）**：
   - 确认最终改动包（OPSD 窗口 + `R>L` 门控 + 情况 A `batch=512, max_mb=0` + `\n` 对齐）；
   - 统一排期：**ALFWorld 修复版 1.5B/7B**、**WebShop 7B**、**ALFWorld 三支柱消融（`w/o Tree` / `w/o OPSD` / `w/o SFT`）**、**Search-QA 7B 51,713 题 7 基准终评**与论文写作。

### 5.3 核心归档资料索引
- 本会话审计报告：[成熟代码库逐行对标审计报告.md](file:///C:/Users/12538/.gemini/antigravity/brain/eaf195f4-5259-4433-b689-4e1c28873cf1/%E6%88%90%E7%86%9F%E4%BB%A3%E7%A0%81%E5%BA%93%E9%80%90%E8%A1%8C%E5%AF%B9%E6%A0%87%E5%AE%A1%E8%AE%A1%E6%8A%A5%E5%91%8A.md)（*注：其中关于“问题 2 更新次数”与“问题 3 `4/4` SFT”的后续纠偏结论以本交接文档第三节最终定案为准*）
- 实验结论日志与排期：[实验结论日志.md](file:///C:/Users/12538/.gemini/antigravity/brain/eaf195f4-5259-4433-b689-4e1c28873cf1/%E5%AE%9E%E9%AA%8C%E7%BB%93%E8%AE%BA%E6%97%A5%E5%BF%97.md) / [后续决策与排期.md](file:///C:/Users/12538/.gemini/antigravity/brain/eaf195f4-5259-4433-b689-4e1c28873cf1/%E5%90%8E%E7%BB%AD%E5%86%B3%E7%AD%96%E4%B8%8E%E6%8E%92%E6%9C%9F.md)
- 历史方法宪法与机制分析（前会话归档）：[TREE_EDGE_UNIFIED_METHOD_DESIGN_LOCKED.md](file:///C:/Users/12538/.gemini/antigravity/brain/784a78b3-a086-4a51-9c28-5dd09b45468e/TREE_EDGE_UNIFIED_METHOD_DESIGN_LOCKED.md) / [T079_MECHANISM_ANALYSIS_LOG.md](file:///C:/Users/12538/.gemini/antigravity/brain/784a78b3-a086-4a51-9c28-5dd09b45468e/T079_MECHANISM_ANALYSIS_LOG.md)
