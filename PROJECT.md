# FinGRPO-Lite 项目总览

**小预算下金融数值推理模型的强化学习：奖励塑形与反事实评估**

一个单卡 4090、总 GPU 用量约 113 分钟（训练 85.3 分钟 + 评估 48.2 分钟，E1/E2 并行节省约 20 分钟墙钟）完成的 RLVR 研究项目：在 FinQA 金融数值推理任务上，用 GRPO + LoRA 训练 Qwen2.5-1.5B-Instruct，系统比较三种奖励函数的学习信号与下游迁移，并给出一个紧预算下可复现的改进配方。

> 本文档经 Phase 5 科学性审计修订：所有提升表述限定指标口径并附配对检验结果；训练预算、token 数、样本数以产物文件核实为准；与实现不符的签名描述按实际代码修正。修订记录见第 10 节。

---

## 1. 问题定义

RLVR（Reinforcement Learning with Verifiable Rewards）的思路是不标注解题过程，只用最终答案的对错给模型打分。把它用在金融计算上有两个没有认真回答的问题：

1. **打分粒度**：主流做法是全对 1 分、否则 0 分。答案错 0.1% 和错 90% 得分相同，模型从奖励里得不到"错在哪、离对多远"的信息。金融场景的错误是有结构的，这些结构没有被利用。
2. **提升的真实性**：正确率涨了几个点，分不清是模型学会了按表格计算，还是碰巧命中或依赖表面数字。需要一个能区分这些情况的评估工具。

项目分阶段回答这两个问题：Phase 1-2 搭管道和基线，Phase 3-4 做奖励塑形设计、公平对照与反事实评估，Phase 5 验证证据引用程序与反事实执行奖励，Phase 6 完成最终审计与结项（见 results/final/FINAL_AUDIT_REPORT.md）。

## 2. 任务与数据

官方 FinQA 划分，seed=42 抽样，超 2048 token 上下文预算的记录剔除：

| split | 官方 | 过滤后 | 保留 | 过滤原因（主要） |
|-------|------|--------|------|------------------|
| train | 6251 | 3539 | **512**（训练池） | ambiguous_unit 2465 / nonnumeric 199 / missing_answer 48 |
| validation | 883 | 500 | **100**（开发集） | ambiguous_unit 356 / nonnumeric 15 / missing_answer 12 |
| test | 1147 | 659 | 659（保留未动用） | ambiguous_unit 442 / nonnumeric 32 / missing_answer 14 |

- 任务保留答案带显式 `%`、`$` 或 thousand/million/billion 后缀的样本；纯裸值剔除。这是选择性子集，报告时同时报覆盖率，不冒充完整 FinQA 成绩。
- **主指标**：以 qa.answer 为 canonical target 的 rounding-aware strict accuracy（±0.1% 内算对）。
- **辅助指标**：UAR 分级得分（0 / 0.2 / 0.5 / 1.0 四档，对应 ±20% / ±1% / ±0.1%），及 UAR mean score（四档加权平均）。

## 3. 方法

### 3.1 Prompt 协议（P2）

基座模型直接回答 FinQA 的解析率只有 26%（LaTeX 格式浪费 token、截断率 19.3%）。三个 prompt 变体离线校准后冻结 P2 协议：答案优先、禁 LaTeX、单位进 `<answer>` 标签。解析率 26% → 87.5%，截断 19.3% → 3.6%。

### 3.2 三种奖励函数（公平对照的核心变量）

| 奖励 | 规则 | 作用 |
|------|------|------|
| Binary | 全对 1.0，否则 0.0 | 主流做法基线 |
| UAR | 四级部分分（1.0 / 0.5 / 0.2 / 0.0，按相对/绝对误差阈值） | 部分学分假设 |
| FCAR | 严格正确 = 1.0；答案命中任一已验证 hard negative（±1% 容差匹配）= 0.0；其余退化为 UAR | 金融错误感知塑形 |

**Hard negative 生成（按实际代码实现，src/hard_negatives.py + src/finqa_program.py）**：突变 M1-M4 作用于 gold program，M5 作用于 percent 答案——

- M1：subtract 操作数对调（变化量符号取反）
- M2：divide 操作数取倒（倒数错误）
- M3：增长率分母错用基期值（divide(subtract(a,b), b) → divide(…, a)）
- M4：add ↔ subtract 操作符翻转
- M5：percent ↔ ratio 滑移（25% ↔ 0.25，答案层，不在程序层）

每个负例经验证：有限值、单位兼容、超出 strict 正确容差、不与 gold 或已有负例重复。**注意**：实现中没有"百分比缩放错误""单位换算错误"的程序级突变签名（percent/ratio 方向在 gold 验证时按 scale 对齐处理）。程序不支持的样本不产生负例，FCAR 在这些样本上退化为 UAR。

### 3.3 反事实评估集 TwinFinQA

程序化生成三类变体（全部经 gold program 重算验证，正确答案同步重算，gold 信息不进 prompt）：

- **CF-R**（30 条）：扰动参与计算的唯一上下文常数，正确答案随之改变；
- **CF-D**（29 条）：扰动不参与计算的干扰数字，正确答案不变；
- **CF-U**（5 条）：全表单位 million→thousand 缩放 + 程序常数同步缩放，比率答案不变。

质量红线：变异位置必须全上下文唯一，验证不过直接跳过。单元测试 49 项全过。

### 3.4 E4 配方（三处同时改动）

E4 与 E1-E3 **同时改动了三处**：训练池 512 → 161 条（仅保留 FCAR 激活子集）、学习率 5e-6 → 1.5e-5、步数 50 → 100。因此 E4 的任何提升**无法归因到单一因素**，E4 是配方验证而非消融。

## 4. 实验与结果

### 4.1 训练预算核实（以产物文件为准）

GRPO 有效 batch = per_device_batch 4 × grad_accum 4 = 16 补全/步；num_generations 4 → **每步 4 个 prompt、每组 4 个生成**。

| Arm | 步数 | prompt 槽位 | 补全总数 | 累计 token | 训练 GPU 时间 |
|-----|------|------------|---------|-----------|--------------|
| E1 Binary | 50 | 200 | 800 | 954,880 | 20.1 min |
| E2 UAR | 50 | 200 | 800 | 954,523 | 20.1 min（与 E1 并行） |
| E3 FCAR | 50 | 200 | 800 | 957,679 | 15.2 min |
| E4 | 100 | 400 | 1600 | 1,809,660 | 29.9 min |

评估 GPU 时间：E0 4.1 + 四臂 dev（5.8-6.9 each）+ 五次反事实（2.0-4.8 each）= **48.2 min**。训练 85.3 + 评估 48.2 ≈ **133 GPU 分钟**（按墙钟口径约 113 分钟）。

### 4.2 训练侧：学习信号观察

| Arm | 最后10步平均奖励 | 最后10步零方差组占比 |
|-----|------------------|---------------------|
| E1 Binary | 0.006 | 97.5% |
| E2 UAR | 0.028 | 70.0% |
| E3 FCAR | 0.049 | 62.5% |

**解读边界**：零方差组占比 97.5% 指该批次内 GRPO 组间 advantage 全为 0、该批次不产生策略梯度更新——不等于"所有梯度为零"（KL 项等仍可能产生更新）。**hard negative 覆盖率 31.5% 不等于有效学习信号占比**——覆盖率外的样本 FCAR 退化为 UAR（仍有部分学分信号），覆盖率内也只有部分样本产生非零方差组。

### 4.3 开发集迁移（100 题，greedy，逐样本配对）

| 指标 | E0 | E1 | E2 | E3 | E4 |
|------|----|----|----|----|----|
| strict accuracy | 4.0% | 4.0% | 4.0% | 4.0% | 4.0% |
| UAR mean score | 0.079 | 0.081 | 0.081 | 0.081 | 0.109 |
| 0.5 档（±1%） | 1 | 1 | 1 | 1 | 5 |
| 0.2 档（±20%） | 17 | 18 | 18 | 18 | 22 |

**E4 vs E0 配对检验（100 个相同样本 ID；10,000 次配对 bootstrap，seed=42）**：

- UAR mean score 差异 +0.030，95% CI **[-0.012, +0.070]，包含零**；
- strict accuracy：E4 独对 2 题、E0 独对 2 题，McNemar 精确检验 p = 1.0。

**表述规范**："38%"只能说成——E4 的 UAR mean score 相对基线提高约 38%（0.079→0.109），该差异的配对 95% 置信区间包含零，**不构成统计显著的改进声称**；它是与训练侧信号改善方向一致的方向性观察，留待更大预算验证。

### 4.4 反事实评估（64 变体，greedy）

| Arm | CF-R (n=30) | CF-D (n=29) | CF-U (n=5) | overall |
|-----|------------|------------|-----------|---------|
| E0 | 6.7% | 0% | 0% | 3.1% |
| E1-E3 | 6.7% | 0% | 0% | 3.1% |
| E4 | 3.3% | 3.4% | 0% | 3.1% |

**观察（限定为行为描述，不断言成因）**：CF-D 变体正确答案未变，各臂几乎全错；CF-U 单位缩放变体全错。模型输出对上下文数值的依赖未通过反事实检验——这是"什么没做到"的证据；4% strict 的成因（数字先验 / 表格阅读 / 碰巧命中）需要逐样本归因实验才能断言，本文不下因果结论。

## 5. 主要结论（按证据强度分级）

**有对照支持的**：
1. 奖励塑形改变训练侧信号分布（E1-E3 同配置对照：零方差组占比 97.5% → 62.5%）。
2. Binary 奖励在 50 步 × 200 prompt 槽位预算下 dev 无迁移（四臂 strict 全部 4.0%）。

**方向性观察（CI 含零，未达统计显著）**：
3. E4 配方下 UAR mean score 相对提高约 38%，方向与训练信号改善一致；三因素同时改动，无法归因单一因素。

**评估工具类产出**：
4. TwinFinQA 反事实集 + 49 项单元测试；CF-D/CF-U 检验未通过是稳健的行为级发现。

## 6. 工程要点（踩坑记录）

- 环境离线化：服务器仅通国内源，transformers 5.x 因 CUDA kernels 需联网降级 4.57.1，datasets 降 4.4.1；模型走 ModelScope。
- 大文件传输：scp 大文件被掐断，改用 SSH stdin 流式 + dd seek 断点续传。
- 生成器静默 bug：`Decimal.normalize()` 对尾随零输出科学计数法（150 → "1.5E+2"），字符串替换静默失败；变异记录未传递导致 prompt 与上下文 hash 不反映修改。修复后变体覆盖 60 → 64。教训：变异类生成器必须有 hash 一致性断言。
- 后台链式任务：nohup 链式评估要看 rc 和日志而不是时间戳——counterfactual_eval.py 漏传服务器导致 4 个评估秒崩。

## 7. 仓库结构

```
src/
  data.py              # FinQA 处理、P0/P1/P2 prompt、v2 数据池
  prompts.py           # 三变体 prompt 模板
  numerical_parser.py  # 答案抽取与量值解析（percent/currency/plain）
  finqa_program.py     # 受限解释器 + M1-M5 程序突变
  hard_negatives.py    # 验证式负例生成
  rewards.py           # binary / uar / fcar
  train.py             # GRPO + LoRA 训练入口
  evaluate.py          # 确定性 dev/test 评估
  counterfactual.py    # TwinFinQA 变体生成
  counterfactual_eval.py
  reward_audit.py      # 离线奖励审计
  evidence_binding.py  # Phase 5：证据引用绑定
  grounded_program.py  # Phase 5：grounded program 表示与执行
configs/               # binary / uar / fcar / fcar_e4 / smoke / phase5_*
scripts/               # 数据下载、环境、训练评估编排、分析出图、grounded 数据扫描
tests/                 # 单元测试（49 项旧 + Phase 5 新增）
results/
  phase_1_2_report.md
  phase3_4_report.md
  phase4/              # adapter、评估明细、metrics.csv、figures/
  phase5_report.md     # Phase 5 报告
  final/               # Phase 6 审计与结项（metric_audit / FINAL_AUDIT_REPORT / SHA256SUMS）
data/
  finqa_raw/           # 官方 FinQA 本地副本（pinned revision 0f16e286）
  grounded_manifest.json
  grounded_train.jsonl / grounded_dev.jsonl
```

## 8. 复现指南

```bash
# 环境（离线服务器示例，详见 README.md）
export FIN_DATA_ROOT=/root/rivermind-data
bash scripts/setup.sh && source "$FIN_DATA_ROOT/venv/bin/activate"
bash scripts/download_finqa.sh

# 数据处理与测试
python -m src.data --raw-dir $FIN_DATA_ROOT/finqa/raw \
  --output-dir $FIN_DATA_ROOT/finqa/processed_v2 \
  --train-size 512 --validation-size 100 --variant p2
pytest -q

# 正式实验（示例：E3 FCAR）
python -m src.train --config configs/fcar.yaml \
  --data $FIN_DATA_ROOT/finqa/processed_v2/train.jsonl \
  --output $FIN_DATA_ROOT/training/e3_fcar --max-steps 50

# 评估 / 反事实 / 出图
bash scripts/run_evals.sh
python scripts/build_phase4_analysis.py
```

## 9. 边界与后续

- strict accuracy 4% 未动；E4 的 UAR 均分提升 CI 含零，需更大预算复验。
- FCAR 负例覆盖 31.5%；M1-M4 依赖可执行程序，解释器不支持的表格操作直接跳过。
- CF-U 仅 5 条，统计功效低；反事实集未做人工审核。
- Phase 5（已结项）：Counterfactual Grounded Execution Reward——grounded dev 88 条上执行准确率 0%→53.4%（P1 SFT），CGER 与 Binary 在 30 步预算内不可判定。详见 results/phase5_report.md 与 results/final/FINAL_AUDIT_REPORT.md。

## 10. 审计修订记录（2026-12-10）

1. "准确率提高38%"统一改为"UAR mean score 相对提高约38%"，补充配对 bootstrap 95% CI [-0.012, +0.070]（含零）与 McNemar p=1.0。
2. 明确 E4 同时改动训练池（512→161）、学习率（5e-6→1.5e-5）、步数（50→100），不可单因素归因。
3. 区分 hard negative 覆盖率（31.5%）与实际有效学习信号占比，不再混用。
4. "零方差 → 没有梯度可学"改为准确表述：组内 advantage 为零、该批次不产生策略梯度更新。
5. 删除"4% 正确率主要来自数字先验"因果结论，改为 CF-D/CF-U 行为级观察。
6. 训练组数按产物核实：每步 4 prompt × 4 生成 = 16 补全（此前写 8 prompt/步，有误）；补全总数、累计 token、GPU 分钟逐臂列出。
7. FinQA processed_v2 样本数核实：train 512 / dev 100 / test 659（未动用），含过滤原因分布。
8. 新增 E0 vs E4 逐样本配对检验（10,000 次 bootstrap + McNemar 精确检验）。
9. 保留全部失败结果（strict 4%、反事实平坦、评估秒崩事件）。
10. M1-M5 描述按实际代码修正（此前描述的"百分比缩放、单位换算、精度近似"签名与实现不符；实际为操作数对调/取倒/基期分母/操作符翻转/percent-ratio 滑移）。
