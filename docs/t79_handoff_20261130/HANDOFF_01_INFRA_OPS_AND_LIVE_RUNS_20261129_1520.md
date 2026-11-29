# 交接文档 01：服务器拓扑、硬性安全红线、三线实时进度与运维 SOP（2026-11-29 15:20 更新版）

> **文档角色**：面向新对话的**运维、安全红线、现网实时进度与今日进展总交接包**（配套统一方法、今日源码深度审计定案、竞品对账与后续探针/实验排期见 [HANDOFF_02_UNIFIED_METHOD_AUDIT_AND_PLAN_20261129_1520.md](./HANDOFF_02_UNIFIED_METHOD_AUDIT_AND_PLAN_20261129_1520.md)）。  
> **交接时间**：2026-11-29 15:20 CST（基于早间 `03:06` 原交接包全面更新）  
> **建议新对话首步动作**：先完整通读本文件与 `HANDOFF_02`，再加载全局技能 `rl-training-diagnosis`（路径 `C:\Users\12538\.gemini\config\skills\rl-training-diagnosis\SKILL.md`）。

---

## 一、绝对不可触碰的硬性安全红线（HARD SAFETY CONSTRAINTS）

> [!CAUTION]
> **任何时候严禁违反以下 5 条红线：**
> 1. **`248`（`zehao@172.18.167.248`）**：GPU 7 硬件故障，**绝对禁止运行 `nvidia-smi`、`pynvml`、`nccl` 或任何 GPU/NVML 探针命令**！只能用 `ps` / `step_metrics.jsonl` / 日志检查训练状态。可用卡仅限 `0,1,2,3`（在跑期严禁插队），**严禁触碰 GPUs 4–6** 及其他用户进程；不要改动旧 `tree-edge-t79-perf` 归档仓。
> 2. **`251`（`zehao@172.18.167.251`）**：单次 SSH **必须带 `-o ClearAllForwardings=yes`**（保护 `:29790` W&B 代理隧道）。只允许监控/使用 **GPUs 5, 6（`--id=5,6`）**（GPU 7 跑 `:29700` 共享 Embedding 服务，严禁抢占 GPU 7！）。**严禁触碰 GPUs 0–4** 及 `chengyan` 等其他用户进程。
> 3. **`31`（`zehao@172.18.166.31`）**：单次 SSH **必须带 `-o ClearAllForwardings=yes`**（保护 `:29790` W&B 隧道）。只允许监控/使用 **GPU 2（`--id=2`）**，**严禁触碰 GPUs 0, 1, 3**。
> 4. **`249`**：**严禁触碰任何 GPU**。
> 5. **严禁未经用户明确点头就停机、重启、杀进程或修改在跑实验超参**；在 Windows PowerShell 通过 SSH 传多行脚本时，统一用单引号 `@' ... '@ -replace "\`r", "" | ssh ... "bash -s"`，避免 `$var` 插值与 `\r` 报错。

---

## 二、当前 3 个正式在跑实验总览（截至 2026-11-29 15:17，全部稳跑不动）

| 领域 & 模型 | 机器 & GPU | 代码仓 & Conda | 运行目录 & PGID & W&B | 截至 2026-11-29 15:17 实测进度 | 关键备注与今日变更 |
|---|---|---|---|---|---|
| **ALFWorld 1.5B** (150 步正式) | `248` 4×3090 (`0,1,2,3`) | `/home/zehao/echo-collab/T079/tree-edge-alfworld-v2`<br>`/home/zehao/.conda/envs/tree-edge-alfworld/bin/python3.11` | 目录：`alfworld-phase-tree-v2-1.5b-formal-clean-150s-4x3090-248-20261128`<br>PGID：**`1512752`**<br>W&B：**`6qwsxh5z`** | **Step 130 / 150**（`~625s/步`，**约 3.5h 后 ~18:45 完训**）<br>Bank-Free `valid_unseen (134)`：<br>S10 `10.45%` → S30 `38.81%` → S50 `41.04%` → S60 `52.99%` → S100 `56.72%` → S110 `64.18%` → **S120 `67.16%`**（仍在爬坡！）<br>S100–S123 `ppo_kl=0.0005`, `clipfrac=0.5%`, `ent=0.894` | **绝不打断！** 跑完 S150 卡空出后立即依次做：① 全量 Bank-Free 终测（`seen 140 + unseen 134`）；② **3 分钟离线 GPU 梯度探针**；③ **反向挑刺 S150 复盘**。<br>今日已给 `alfworld_reflector_v3.py` 同步防重复产出提示词（备份 `.bak_20261129_pre_antidup`，8/8 pytest 全绿，供下轮/7B 用）。 |
| **WebShop 1.5B 二值统一版** (150 步正式，今日新拉) | `251` 2×3090 (`5,6`) | `/home/zehao/echo-collab/T079/tree-edge-webshop-phase`<br>`/home/zehao/.conda/envs/tree-edge/bin/python` | 目录：`webshop-phase-tree-1.5b-binary-unified-150s-2x3090-251-20261129`<br>PGID：**`1992122`**<br>脚本：`start_webshop_phase_tree_binary_1.5b_formal_2x3090_251.sh` | **Step 6 / 150**（`~852s/步`，**约 3.3h 后到 S20 早查**）<br>S1–S4 实测 `expanded_rows=3054`, `opt_steps=6.0`, `VRAM ~7.1 GiB` | **今日核心成果**：旧连续版（`n7mmjfo2`）已完训 S150，官方 500 题 Bank-Free 终测 **Score `83.78%`（超 GRASP `81.3%` `+2.48pt`） / SR `64.60%`**。<br>复盘发现两根因：① 社区 `verl-agent`/GRASP/SKILLRL 全用二值 `10/0`；② `task/init` 缩词规则串页污染 `item_page`。已修 `webshop_reflector_v3.py`（二值提示词 + `< prev` 回退 + phase-aware `task` + 防重复，14+8 单测全绿）并按严格 `binary + 0.40/0.40 无 bw` 重拉。**当前不动稳跑，S20 早查回退率与规则原文，S50 观察后期行数。** |
| **Search-QA 7B 统一终版** (200 步正式) | `31` 1×A40 (`GPU 2`) | `/home/zehao/echo-collab/T079/tree-edge-t79-perf`<br>`/home/zehao/.conda/envs/tree-edge/bin/python` | 目录：`t79v2-unified-7b-1plus1-2t4s-lr15e5-sftlen-1xa40-31-20261129`<br>PGID：**`2435865`**<br>W&B：**`glzumc4a`** | **Step 12 / 200**（`~64.5m/步`，下个节点 **S30 明早**）<br>S10 库 `3T+5S` 原文全干净，`exp_ab` 为正（`+0.25~+0.75`） | **今日真机验证结案（不动继续跑）**：S6–S10 命中率低系冷启动库小；在 `31:29700` 实测余弦随库增长自动收敛（`Step>=0.30`: `S5 5% → S10 20% → S20 40% → S50 65% → S100 75%`；`Task>=0.40`: `12.5% → 50%`），且 `[0.34, 0.40)` 100% 为离题误配。S30 复核爬坡与首轮淘汰，S50 对标旧 7B `0.4195`。 |

---

## 三、服务器配套常驻服务、端口与隧道地图（切换对话后必查！）

| 服务 | 所在机器 & 端口 | 说明与健康检查 / 排障要点 |
|---|---|---|
| **共享 Embedding (`Qwen3-Embedding-0.6B`)** | `248:29700`、`251:29700`（GPU 7）、`31:29700` | 健康检查：`curl -sf http://127.0.0.1:29700/health`。调用时若脚本使用 `ExperienceMemory`，需设 `EDGE_EMBED_URL="http://127.0.0.1:29700"` 避免重复加载本地模型。 |
| **Search-R1 Wiki-2018 检索服务 (`E5-base-v2` top-3)** | `31:29661` (`/retrieve`) | 供 Search-QA 7B 训练与 7 基准评测使用。检查：`ss -ltn \| grep 29661`。 |
| **Reflector 统一网关（`gpt-6.1-sol` 多上游容灾）** | 宿主 `251:29663`（`/home/zehao/echo-collab/T073/reflector_gateway.py`），反向隧道透传给 `31:29663` 与 `248:29663` | `slot=1` 偶发 95s 超时、`slot=2` 503 后自动切 `slot=3` 2–4 秒返回 200，正式反思超时充裕正常；`31` 启动脚本配了 `SKIP_REFLECTOR_LIVE_PREFLIGHT=1`。 |
| **ALFWorld 16 端口微服务池 (`alfworld_server_v2`)** | `248:29811–29826` | 每题独占 1 端口（`/step_batch` + `/clone_session`），4×3090 单步 `~10.4m`。 |
| **WebShop 4 端口微服务池 (`webshop_server_v2`)** | `251:29671–29674` | 共享 `SimServer` + Lucene JVM，`/clone_batch` `0.15 ms`。 |
| **⚠️ W&B 反向代理隧道 (`:29790 → 本机 127.0.0.1:7890`)** | `251:29790` 与 `31:29790`（`248` 本机自带 `7890`） | 新对话首巡务必检查 `ss -ltn \| grep 29790`；若断开从本机重拉：`ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -R 29790:127.0.0.1:7890 zehao@172.18.167.251`（`31` 同理）。 |

> **后台静默哨兵说明**：旧对话挂了本机脚本 `C:\Users\12538\.gemini\antigravity\brain\eaf195f4-5259-4433-b689-4e1c28873cf1\scratch\tree_edge_sentinel.py`（监测里程碑 `248:150, 251:20,50,100,150, 31:30,50,100,150,200`）。切新对话后旧会话后台 task 不再唤醒新对话，新对话可按需用 `/schedule` 或复用该脚本重挂。

---

## 四、用户风格、协作铁律与今日新增踩坑教训（新助手务必牢记！）

1. **绝不隐瞒、绝不偷改、绝不拍脑袋**：任何超参/代码修改必先征求用户同意；不得凭记忆报历史参数或竞品数字（引用室友论文 GRASP / `examples/grpo_trainer/run_*_edge.sh` 必须直接核对原脚本与原 PDF，**今日曾把 Search-R1 的 `n=5` 与室友 `run_search_edge.sh` 的 `GROUP_SIZE=8` 串台，引以为戒！**）。
2. **禁止过度压缩跳步，也禁止一知半解就下断言**：
   - 讲清楚机制与数据必须给出**完整乘法账与逐帧推演**，绝不靠“没问题”敷衍带过；
   - 审阈值、经验质量、阶段分叉与门控时，**必须盲读真实轨迹/规则原文**（今日追查 `R > L` 真实轨迹才挖出 `9.6%` 相同里程碑下游噪声 bug）；
   - 判一个参数是不是 bug 之前，必须把 **学习率 (`lr`) × 更新步数 × 树展开行数 × `consolidate_kd_first_mb` 稀释联动** 全盘算清，绝不孤立看单一指标。
3. **验证驱动修改**：用户明确要求**“拿离线数据测真实梯度和方向来证明改动有效”**，且**先把待做实验全部汇总清楚再统一安排时间**，严禁先斩后奏。
4. **代码修改防护**：原地修改文件绝不用 `open(p,"w").write(open(p).read()...)`；改完必跑对应 `pytest` 并核对实际通过用例数。
5. **沟通风格**：直白、诚实、有据可查的中文；出错立刻认错并用真机数据纠偏，零说教、零强行圆场。

---

## 五、新对话一键开场指令（直接复制粘贴即可无缝接力）

```text
我们继续 Tree-EDGE 三域实验监控、ALFWorld S150 离线梯度探针与后续排期。请先完整阅读以下两份最新交接文档（2026-11-29 15:20 更新版），严格遵守其中的所有硬性安全红线与协作规范，并加载 rl-training-diagnosis 技能：
1. C:\Users\12538\.gemini\antigravity\brain\eaf195f4-5259-4433-b689-4e1c28873cf1\HANDOFF_01_INFRA_OPS_AND_LIVE_RUNS_20261129_1520.md
2. C:\Users\12538\.gemini\antigravity\brain\eaf195f4-5259-4433-b689-4e1c28873cf1\HANDOFF_02_UNIFIED_METHOD_AUDIT_AND_PLAN_20261129_1520.md

读完后先帮我快速巡检一遍 248 (ALFWorld 1.5B, 目标 S150)、251 (WebShop 1.5B 二值统一版, 下个节点 S20)、31 (Search-QA 7B 统一版, 下个节点 S30) 三个在跑任务的最新进度与隧道健康（注意 248 严禁 nvidia-smi，251/31 必带 -o ClearAllForwardings=yes），然后简要汇报状态。
```
