# FinGRPO-Lite（中文说明）

**单卡预算下的金融数值推理：奖励塑形与反事实评估**

一个研究问题，一个诚实的回答：Qwen2.5-1.5B-Instruct + LoRA、单张 RTX 4090、约 180 GPU 分钟预算，RLVR 的奖励塑形能否提升 FinQA 准确率——如果不能，什么才能真正起作用？

所有数字均从原始产物重算复核（审计见 [results/final/metric_audit.md](results/final/metric_audit.md)），架构图与数据流见 [docs/assets](docs/assets) 与 [README.md](README.md)。

## 核心结论

| 问题 | 回答 |
|---|---|
| 分级奖励（UAR/FCAR）能否提升直接回答准确率？ | **不能。** E0–E4 五臂 strict accuracy 全部停在 4.0%（dev n=100）。但分级奖励确实放大了学习信号：非零方差 GRPO 组占比 2.5% → 37.5%。 |
| E4 配方（池+学习率+步数同时加大）是否有效？ | 仅方向性：UAR mean score 0.079 → 0.109（相对 +38%），配对 95% CI **[−0.011, +0.070] 含零**，不构成显著改进。 |
| 什么真正起作用？ | **Grounded program + 3.6 分钟 SFT**：88 条 grounded dev 子集上执行准确率 **0% → 53.4%**（McNemar p ≈ 1.4e-14），合法证据引用率 98.9%。 |
| CGER（反事实执行奖励）是否优于 Binary-Exec？ | **本预算下不可判定。** 各 30 步 GRPO、共享 SFT adapter、同池同种子：贪心补全 96.6% 逐字节相同，全部配对差异为 0，分级奖励事件 3/480。 |

项目完整保留全部负面结果：失败实验、零效应、流程事故都有记录，不做选择性报告。

## 模型到底在做什么

模型不做自由发挥的数值回答，而是输出带位置证据引用的受限程序，由白名单解释器执行——不执行任意 Python、禁止裸字面量、硬编码答案计 0 分：

```
PROGRAM: divide(C2, C20), multiply(#0, CONST_100)
```

同一个程序会在反事实扰动的环境中重复执行（TwinFinQA：CF-R 相关扰动 / CF-D 干扰扰动 / CF-U 单位不变，全部独立重算验证）——这既是评估（反事实鲁棒性），也是奖励（CGER = 0.5×原题 + 0.5×反事实均值），零额外模型调用。

## 快速开始

```bash
# 1. 环境（离线服务器设计，详见 scripts/setup.sh）
bash scripts/setup.sh
bash scripts/download_finqa.sh          # 官方 FinQA @ 0f16e286，md5 校验

# 2. 数据与测试（纯 CPU）
python -m src.data --raw-dir $FIN_DATA_ROOT/finqa/raw \
  --output-dir $FIN_DATA_ROOT/finqa/processed_v2 --train-size 512 --validation-size 100 --variant p2
pytest -q                               # 68 项测试

# 3. Phase 5 grounded 流水线（扫描 + 变体构造纯 CPU）
python scripts/grounded_scan.py
python scripts/build_grounded_gpu_data.py

# 4. GPU 训练与评估（Phase 5 全套约 27 分钟）
bash scripts/launch_phase5_gpu.sh

# 5. 分析与审计（重算全部报告指标）
python scripts/final_audit.py
```

推理 Demo（本地 checkpoint 可离线跑）：

```bash
python demo/run_demo.py --adapter results/phase5_p1_sft_adapter --case 2
```

## 方法要点

- **奖励**：直接回答用 Binary / UAR（±0.1%/±1%/±20% 分档）/ FCAR（程序突变硬负例）；程序模式用 Binary-Exec / CGER。
- **数据**：单位显式的 FinQA 子集（官方 train 全集转换率 8.2%，跳过原因全量记录）。证据绑定给每个表格/文本数字位置 ID；变体必须通过重算验证与布局校验。详见 [docs/counterfactual_data_card.md](docs/counterfactual_data_card.md)。
- **统计**：逐样本配对 McNemar + 10,000 次 bootstrap（seed 42）；反事实对比按原题聚类重采样。完整方法与 19 章细节见 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)。

## 失败分析（有意保留）

- 直接回答 GRPO 在 2.5%→37.5% 非零方差组改善下 strict accuracy 纹丝不动——密集奖励拓宽了梯度通道，但教不会 1.5B 模型去计算。
- CGER 分级奖励仅 3/480 次触发；离线重评分发现 1/88 的 dev 差异。SFT 后的程序几乎总是"全对或全错"，反事实分级最能发挥价值的"部分正确"区间很罕见。
- GRPO rollout 补全未持久化（流程缺陷，已记录），3 次分级事件无法逐条复原。
- 流水线事故（TRL completion 格式崩溃、Decimal 科学计数法 bug、percent 变体缩放方向 bug）连同修复一并写入报告。

## 计算预算

总计 178.6 GPU 分钟（逐次运行求和；E1/E2 并行，墙钟约 158 分钟），预算 180 分钟。性价比最高的单项干预是 3.6 分钟的 P1 SFT。48GB 卡上峰值显存 9.0 GB。

## 许可与数据归属

- **FinQA**（Chen et al., EMNLP 2021）：MIT License，© 2021 Zhiyu Chen，pinned `0f16e286`。财报文本版权归原发布方。
- **Qwen2.5-1.5B-Instruct**：Apache 2.0。
- **本仓库代码与衍生数据**：MIT。
- 公开前检查清单：核实 FinQA 衍生变体数据的再分发条款；运行密钥扫描；未经项目所有者确认不推送仓库、不发布权重。

## 已知局限

1. 仅 dev 结果（n=100 / n=88）、单种子；**没有 test 集成绩**——预算在冻结测试评估前耗尽（复现命令已提供）。
2. FinQA 选择性子集，不宣称 full-FinQA 性能。
3. 官方 train/dev 存在 197 个文档重叠——官方划分固有的跨划分泄漏风险，如实披露。
4. CGER vs Binary-Exec 在 30 步内不可判定；训练 rollout 未持久化。
5. 证据绑定为位置级而非语义级；反事实验证是程序自动检查，非专家人工审核。
6. 单一模型家族与规模（Qwen2.5-1.5B，仅 LoRA）。
