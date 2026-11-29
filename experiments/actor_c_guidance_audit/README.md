# Tree-EDGE C 批次 Actor 指导语验证

本实验使用冻结的 ALFWorld S140 和 WebShop S70 Actor，在恢复后的真实历史树分叉上比较三个条件。Plain 在初始状态无经验，内部阶段保留路径上已有的 Task 经验并使用原指导语。Original 和 Revised 引用完全相同的 Task 与 Step 内容。Revised 在两种 WITH_MEMORY 模板中各替换一句指导语。根分叉新增 Task 经验贯穿余下轨迹，内部新增 Step 经验在第一个原生阶段边界结束时撤除。此后继续执行到任务终止或原任务剩余步数用尽，期间冻结经验输入。

## 历史样本

在每个环境选择 48 个不同实例。历史有益、有害、中性各 16 个。每一类尽量包括 4 个根分叉。分层使用真实分叉深度和原训练进度的三个区间。每个候选需要有同一动作前缀上的两个历史分支，以及在分叉前后快照中一致的注入文字。历史分组使用归档左右子树终局成功率差。分叉缺失原始执行动作的前缀会被筛掉。归档 ALFWorld 的轨迹文件限制了每步记录的叶节点数量，因此分层信号来自可见历史叶节点。

WebShop 二值统一版的归档没有 D1 Task 经验。根分叉从 WebShop 较早的 clean-sim040 运行补充。两份归档的历史成功均使用终局分数 1.0 作为判定。购物结果的当前分数使用原生 `task_score`。

实际采样前独立重置并回放两次。回放逐步比对归档观察的可见部分。对于具有完整历史根观测的 ALFWorld 实例，还核对该观测。两次回放完整状态返回、可用动作、历史探测动作后的结果和三组提示词的哈希必须一致。每个正式轨迹重新恢复并校验回放哈希。一条历史分叉的三组用同一实例和同一历史起点。

## 可复现入口

1. 用 `archive.py DOMAIN RUN LAST_STEP OUT.jsonl` 提取候选。ALFWorld 使用正式 v2 clean 归档至 S140。WebShop 使用 binary unified 归档至 S75，并把 clean-sim040 至 S150 的 D1 候选放在候选表前面。
2. 在实验目录解包 `native-source.tar.gz`，用 `launch.sh` 启动隔离运行。参数顺序为环境、独占回环端口、物理 GPU、环境 Python、Actor Python、来源目录、基础权重、adapter、候选表、输出目录。ALFWorld 通过 `ALFWORLD_DATA` 指定原训练数据路径。WebShop 使用原始 small 商品集及对应的 Java 运行时。运行时锁绑定独立输出目录和测试卡。启动后固定 Python 哈希种子。WebShop 发生服务重启时，每次恢复仍须重新通过保存的状态哈希。
3. 用 `package_results.py RUN_ROOT OUTPUT` 校验结果和打包。输入根目录包含 `audit-alfworld` 和 `audit-webshop`。使用 `report.py OUT --domain alfworld INPUTS RESULTS --domain webshop INPUTS RESULTS` 可以单独重新计算分组统计。

运行器将 LoRA 合入本地冻结模型，使用逐样本随机流并批量生成，固定温度、截断、动作和 token 预算。每个分叉每组 3 次。报告按分叉做配对 bootstrap。实际动作合规由环境的可用动作判断，输出格式合规独立判定。报告把历史有益组的 Revised 对 Plain 和 Original 的差值用于评估收益保留，把历史有害组的 Revised 对 Original 的差值用于评估干扰减少。

两张主卡各自运行一个领域。确认另外两张许可测试卡空闲后，可用 `run.py --tail 24` 分担每域后 24 个分叉。辅助进程使用对应主进程的隔离环境服务、输入、参数与 checkpoint，并写入独立结果目录。`merge_workers.py RUN_ROOT --output SNAPSHOT` 仅接纳九条轨迹齐全的分叉，逐域核对两进程清单，将合并后的快照交给打包程序。

## 产物

- `inputs.jsonl` 保存历史分叉、两个经验集合、归档出处、历史左右支信息与恢复哈希。
- `restoration.jsonl` 保存恢复证据与被筛除原因，`preflight.json` 保存覆盖和来源哈希。
- `run.json` 固定参数、模型与输入文件哈希。
- `results.jsonl` 保存逐样本结果、完整提示词和 token、原始响应、执行动作及环境状态。
- `statistics.json` 和 `REPORT.md` 保存均值、配对差值与区间。
- `per-sample.jsonl` 提供逐轨迹的精简结果和动作计数。原始 JSONL 以可无损解压的 gzip 文件交付。
