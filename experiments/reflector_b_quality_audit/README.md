# Tree-EDGE Reflector B 批次离线质量验证

本实验使用 ALFWorld 和 WebShop 的历史分叉轨迹对照 A、B 版 Reflector，并以固定的 1 Task、2 Step 上限比较 B 版每个自然分叉深度最多 2、3、4 条样本时的表现。每个配置重复 3 次。截至每个窗口之前保存的经验库用于三次重复及所有实验组。交付物供后续 ChatGPT 质量审核使用。首个窗口保留先期盲审，后续实验保存原始数据及执行计数。

## 输入与分组

| 任务 | A/B 窗口 | 数量实验窗口 |
| --- | --- | --- |
| ALFWorld | 20、40、65、100、120 | 40、65、120 |
| WebShop | 15、30、75、110、140 | 15、75、140 |

两任务均使用 150 步运行。早、中、晚按 1–50、51–100、101–150 区分。数量窗口优先选每阶段有多个深度可稳定增加到 4 条样本的窗口。WebShop 后半段的分叉主要集中在深度 1 和 3。配置记录全部具体窗口。

- `inputs.jsonl` 保留各窗口历史 Reflector 提交的完整结构化轨迹、分叉和叶节点编号，以及该窗口前 5 步的已归档经验库快照。历史训练流程在本轮 Reflector 调用前还会更新效用和做淘汰。因此这里用的是前一个已保存的快照，与训练中当时内存里的经验库可能有差异。
- A/B 先按深度轮取，再按档案中的原始顺序恢复。ALFWorld A 最多显示 12 条，故该任务两组都用最多 12 条，样本包含历史全失败诊断。WebShop A 最多显示 16 条，故该任务两组都用最多 16 条。
- 数量实验只对自然深度 1–4 取每个深度的前 2、3、4 条，并恢复档案原始顺序。ALFWorld 的历史深度 50 表示全失败诊断，数量实验排除这个哨兵值。配置序列完全相同时，B 版 A/B 响应同时计入数量组；底层 API 调用只计一次。
- 源码快照路径见配置，关键 Python 模块的 SHA-256 与每条请求一起记录。运行时保持相同模型和请求参数，使用 gpt-6.1-sol、max_tokens=4096 和服务默认采样参数。请求先串行发送，随后按用户确认以最多 4 路并发发送。各调用使用独立进程和冻结输入，经验库状态在调用之间独立。模型可用上下文上限以实际请求可用性和响应中返回的 token 数描述。

## 复现方法

在服务器 251 上使用项目已有 tree-edge Python 环境及 Reflector 客户端凭据，确保 A/B 四份候选快照位于项目根目录。脚本默认使用已在此目录冻结的 `inputs.jsonl`。设置新的输出目录并复制该输入可以独立复跑。以下命令从独立实验目录运行。

```bash
umask 077
export CUDA_VISIBLE_DEVICES=''
set -a
source /home/zehao/echo-collab/T079/.edge_reflector_ws.env
set +a
PYTHON=/home/zehao/.conda/envs/tree-edge/bin/python
mkdir -p replay
cp inputs.jsonl replay/inputs.jsonl
"$PYTHON" -B run_experiment.py --root /home/zehao/echo-collab/T079 --out replay --check
"$PYTHON" -B run_experiment.py --root /home/zehao/echo-collab/T079 --out replay --workers 4
```

`--check` 在本地构建每种提示词并验证样本编号。常规执行会向已配置的 Reflector API 请求新生成。每次运行保存独立检查点，`--export` 可重新导出当前记录。如需从档案重建输入，`--prepare` 按配置读取窗口及快照。ALFWorld 的历史经验库取自 248 的 `archive_run/checkpoints`，必要时只读复制到输出目录的 `alfworld_bank_source`。已交付的 `inputs.jsonl` 包含快照原文。

## 审查数据与追溯

evaluation.jsonl 仅保留 ALFWorld 第 20 步的先期评分。后续质量审核、问题诊断及方案选择由 ChatGPT 根据原始证据完成。

`review_experiences.py` 从冻结输入和生成记录建立盲审包，隐藏版本、预算和训练步数，并按盲审编号排列。模型原始输出和候选后处理结果通过 `run_id` 追溯，条目使用从零开始的 `parsed_index`。模型引用的 `source_examples` 从 1 开始，对应 `indices` 指向的档案轨迹。每个请求保留原始 HTTP 响应体、送给 API 的提示词、候选解析器输出、域后处理及预算过滤之后的结果。

解析失败率的分母是得到模型响应的调用，传输及 HTTP 失败另计。域后处理拒绝率的分母是送入域后处理的已解析经验，预算过滤另计。执行计数及记录一致性可用 `python3 -B render_summary.py --require-domain alfworld --require-domain webshop` 验证。
