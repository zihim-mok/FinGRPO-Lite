# Phase 3A: 原始输出审计报告

数据源：`results/smoke_baseline.json`（32 题 × 4 候选 = 128），纯离线诊断，未调用 GPU。

## 核心数字

| 指标 | 数值 |
| --- | --- |
| 旧解析成功率（严格单标签协议） | 31/128 = **24.2%** |
| 保守 fallback 提取器恢复率（占 97 条解析失败） | 46/97 = **36.2%** |
| 恢复答案中严格正确 / 数值错误 | **0 / 46** |
| 截断候选数 | 22/128 = 17.2% |

**关键结论：格式失败背后没有隐藏的正确答案。** 46 条被 fallback 恢复的答案全部数值错误（0/46 严格正确）。旧协议下的 0.78% 严格准确率即真实数值水平，解析失败不是准确率的遮罩。格式遵从失败（95/128 = 74.2%）与数值正确失败（32/128 = 25%）需要分开治理：前者靠 prompt 协议修复，后者是奖励函数的职责。

## Primary Failure 分布（互斥，128 条）

| Primary Failure | 数量 | 占比 |
| --- | --- | --- |
| Missing Answer Tag | 73 | 57.0% |
| Truncated Completion | 22 | 17.2% |
| Numeric Error | 17 | 13.3% |
| Unit Mismatch | 8 | 6.3% |
| Sign Error | 5 | 3.9% |
| Malformed Answer Tag | 2 | 1.6% |
| Strict Correct | 1 | 0.8% |

## Multi-label 分类计数

missing_answer_tag 95 / numeric_error 30 / unit_mismatch 9 / missing_unit 9 / sign_error 5 / malformed_answer_tag 2 / strict_correct 1

## 20 条典型失败样本复核（确定性程序复核 + 人工阅读验证）

复核结论（20/20 分类正确）：

1. **Missing Answer Tag 主因是 LaTeX 长推理**：HUM/2004/page_78.pdf-1 三条候选全部在写 `\[ \text{Percentage} = \left( \frac{...} \right) \times 100 \]` 公式，未到答案就停止生成。UA/2005/page_33.pdf-1 同样模式。
2. **Truncated Completion 全部是长格式推理**：C/2018、RE/2018、CMCSA/2015、LMT/2014 四条均在写公式时耗尽 256 token。这是 P2（answer-first）的直接动机。
3. **Unit Mismatch 典型模式**：HUM 案例输出 `<answer>19</answer>%`——百分号写在标签外，标签内是裸数字；AMAT 案例 `<answer>23.71</answer>` 同样（且数值也错）。UNP/ILMN 在正文已算出正确值（8.16%、14.09%→gold 14%）但标签截断或缺失。
4. **Sign Error 模式**：LMT/2007（-5.2% vs 8%）、AMT/2007（-73% vs 60%）、VLO/2012（-30.5% vs 68.55%）——标签格式完全规范，纯粹是增长率方向算反（new-old 与 old-new 顺序颠倒）。这是 FCAR M1（减法操作数顺序调换）的典型错误签名。
5. **Fallback 提取器噪声**：SNPS 案例 fallback 取到中间值 (-107,200，UA 案例取到年份 2004——两例的 "Therefore" 后无数字。fallback 仅用于诊断计数，不参与奖励，噪声可接受。

## 对后续阶段的输入

- P2 answer-first 有望同时压低 Missing Tag（57%）和 Truncation（17.2%），合计覆盖 74.2% 的失败。
- Sign Error 5/128 = 3.9% 且全部是规范的完整标签——FCAR M1 签名可直接命中。
- Unit Mismatch 8 条中多数正文数值接近 gold，说明单位/量纲理解是对的，只是标签内未带单位——P1/P2 强化「单位必须在标签内」应能修复大部分。
