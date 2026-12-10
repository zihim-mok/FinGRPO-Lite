# TwinFinQA / Grounded 反事实数据卡（Phase 6）

数据版本：`phase5-grounded-v1`（manifest：`data/grounded_manifest.json`，源数据 FinQA pinned revision `0f16e286`）。本数据卡描述项目内构建与使用的全部反事实数据，供人工复核与公开仓库引用。

## 1. 数据规模

| 项 | 值 |
|---|---|
| 保留记录（train 512 + dev 100） | 612 条 |
| 带至少一个已验证反事实变体的记录 | 561 条（91.7%） |
| CF-R 变体事件（Relevant Perturbation） | 535 |
| CF-D 变体事件（Distractor Perturbation） | 550 |
| CF-U 变体事件（Unit Invariance） | 92 |
| GPU 训练实际使用（GRPO 共池） | 451 条记录（SFT 489 行，评估 88 条） |

生成漏斗（train）：CF-R 生成 608 → 验证通过 535（88.0%）；CF-D 生成 601 → 通过 550（91.5%）；CF-U 生成 99 → 通过 92（92.9%），另有 513 条记录因无全表单位缩放条件而未生成 CF-U。

## 2. 三类变体定义与构造规则

- **CF-R（相关扰动）**：扰动**参与 gold program 计算**的唯一上下文常数（变异位置必须全上下文唯一），正确答案随之独立重算。用途：检验程序是否真正依赖被引用的证据。
- **CF-D（干扰扰动）**：扰动**不参与计算**的干扰数字，正确答案不变。用途：检验程序是否被无关数字带偏（假阳性检测）。
- **CF-U（单位不变性）**：全表单位 million→thousand 缩放 + 程序常数同步缩放，比率型答案不变。用途：检验程序对量纲的整体一致性。数量最少（92 事件），**未进入 GRPO 主池**，仅存在于完整数据文件中。

质量红线（全部自动执行）：变异位置全上下文唯一；每个变体用 gold program 在变体环境中独立重算，重算结果与声明的 new_answer 一致才保留（exec mismatch 剔除）；变体环境与原始环境的证据槽位 ID（C1/C2/...）布局完全一致，布局漂移即剔除（layout mismatch）；gold answer/program/标签不进入任何推理 prompt。

## 3. 已知财务语义限制（必须与数据一起披露）

1. **自动程序验证 ≠ 专家人工审核**。所有正确性检查均为解释器重算 + 数值比对；没有财务领域专家逐条核验扰动值在真实财报语境下是否"合理"（例如扰动后的净利润可能为现实中不可能的值）。变体目的是测试计算一致性，不构成合规财务数据。
2. CF-R 扰动选择为"参与计算的唯一常数"，当一个问题有多个语义等价计算路径时，扰动可能破坏其中模型未使用的路径——此时 CF 失败不必然意味着程序错误。
3. 证据绑定为**位置级引用**（表格/文本出现顺序），非语义级：模型无法通过别名理解"同一数值的不同表述"；年份表头也占用引用位（设计上保留为干扰项）。
4. 任务子集为 FinQA 中答案带显式单位（% / $ / thousand 等）且 gold program 可被受限解释器执行的部分（train 全集覆盖率 8.2%，已扫描部分 13.6%）。数字答案与复杂多步程序被排除。
5. 未人工核验的事实：上下文文本摘要（Before/After table）来自 FinQA 原始标注，项目未对其做事实校对。

## 4. 数据构造与过滤流水线

`scripts/grounded_scan.py` → 扫描官方 split（cap 截断）→ `src/counterfactual.py` + `src/evidence_binding.py` 生成/验证变体 → `scripts/build_grounded_gpu_data.py` 切分 SFT/GRPO/eval 包。跳过原因全量记录于 manifest `skip_reasons`（train：nonnumeric_or_bare 1639 / binding_or_verification_failed 1312 / program_not_executable 299）。测试标签全程未访问（test.json 未下载）。

## 5. 供人工复核的代表性案例

18 个案例（6 CF-R + 6 CF-D + 2 CF-U + 4 多变体记录，覆盖不同公司）存于 `results/final/cf_cases.json`，每例包含：原题、gold 答案、gold grounded program、扰动槽位（变更前/后值）、变体正确答案、上下文片段。复核建议步骤：读原题 → 对照上下文找到扰动槽位 → 手工验算变体答案。

## 6. 反事实评估结果摘要（关联）

- 直接回答模式（Phase 1-4，E0-E4）：CF 变体 strict 准确率总体 3.1%，CF-D/CF-U 几乎全错——反事实检验未通过，是"模型未真正依赖上下文"的行为级证据。
- Grounded program 模式（Phase 5，P1-P3）：同一程序在反事实环境迁移准确率（Mode A）54.7%，条件于原题正确时 Mode A 迁移 100%（P1）/ 97.6%（P2/P3）；Mode B 独立重生成 53.4-54.1%。联合口径与分母规则详见 `results/final/metric_audit.md` §1。
