# FinGRPO-Lite Phase 1–2 执行报告

日期：2026-12-09 | 执行：WorkBuddy (GLM) 接替 Codex 完成 | 状态：**全部完成**

## A. 环境信息（实测）

| 项目 | 验证结果 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090，49140 MiB（nvidia-smi 实测），Compute Capability 8.9 |
| 驱动 / CUDA | driver 580.119.02；nvcc 13.0.88 |
| PyTorch | 2.12.1+cu130（`/opt/conda` 全局，**未改动**），CUDA available=True，BF16=True |
| Python | 3.12.13（远程） |
| 隔离 venv 实测版本 | transformers 4.57.1 / trl 1.19.0 / peft 0.22.0 / datasets 4.4.1 / accelerate 1.16.0（清单：`/root/rivermind-data/training/installed_packages.txt`） |
| 磁盘 | 系统盘 30G（overlay）；持久数据盘 **/root/rivermind-data** 49G（df -h 验证，独立 LVM 挂载） |
| OS | Ubuntu 22.04.5 LTS（/etc/os-release 验证）；cgroup 内存上限 ~90GB；128 vCPU |
| 网络 | 出网仅通国内源：PyPI 走清华镜像、ModelScope；HuggingFace / GitHub raw / hf-mirror 不可达 |

版本兼容备注：transformers 5.27 初装后因 kernels 库需要联网下载 CUDA kernel（服务器不通 HF）降级到 4.57.1；datasets 5.2 与 huggingface_hub 版本冲突降级到 4.4.1。最终组合 4.57.1 + trl 1.19.0 + peft 0.22.0 实测训练与推理全通。

## B. 数据集信息

官方 FinQA（github czyssrs/FinQA @ `0f16e28`，md5 校验通过）：

| Split | 原始 | 合格 | 抽样 | 过滤明细 |
| --- | --- | --- | --- | --- |
| train | 6251 | 3539 | **512** | ambiguous_unit 2465 / nonnumeric 199 / missing_answer 48 |
| validation | 883 | 500 | **100**（dev） | ambiguous_unit 356 / nonnumeric 15 / missing_answer 12 |
| test | 1147 | 659 | 659（未动用） | ambiguous_unit 442 / nonnumeric 32 / missing_answer 14 |

- Schema 实测字段：id、pre_text、table、post_text、qa{question, answer, program, program_re, gold_inds, exe_ans, ...}。qa.answer 存在，exe_ans 与 gold_inds 存在但**均未进入 prompt**。
- 受限任务定义：仅保留带显式单位（% / $ / thousand/million/billion）的数值答案；裸数字因表格标题可能隐含量纲被排除（占 train 39.4%，已在 manifest 记录）。
- seed=42 确定性抽样；train/validation/test ID 无交集（代码断言检查）；manifest 保存全部 raw/selected ID 与过滤原因。
- 5 条真实样本示例（见 smoke_baseline.json）：MRO/2014/page_18.pdf-4（gold 9.2%）、HII/2011/page_86.pdf-2（gold 0%）、LMT/2007/page_55.pdf-3（gold 8%）、UAA/2017/page_52.pdf-1（gold 3%）、ETR/2011/page_273.pdf-4（gold 2.93%）。
- 泄漏检查：单测覆盖 gold program/gold_inds 不在 prompt；prompt 长度上限 2048 tokens，超限样本过滤并记录（无截断拼接）。

## C. 工程质量

- 文件：src/（parser、rewards、data、prompts、train、evaluate、utils）+ configs/3 个 yaml + scripts/4 个 sh + tests/3 个；新增 `scripts/show_manifest.py`、`show_summary.py`、`extract_results.py`、`remote_smoke.sh`（远程执行编排）。
- pytest：**远程 14 passed / 0 failed**（transformers 4.57.1 + datasets 4.4.1 环境下复跑通过）。
- 奖励实现：binary 与 UAR 共用同一 parser/归一化/严格阈值；阈值入 config；无 eval()、无按 gold 试乘除 100（仅允许 target 显式为百分比且 |pred|≤1 时的 ratio→percent 单向转换，allow_ratio 字段逐样本记录）。

## D. Baseline Rollout 结果（32 题 × 4 候选 = 128，同一批输出双奖励评分）

| 指标 | 数值 |
| --- | --- |
| 严格正确率（binary） | **0.78%**（1/128） |
| 答案解析成功率（恰好一个合法 answer 标签且可解析） | **24.2%** |
| Binary 分布 | 0.0×127 / 1.0×1 |
| UAR 分布 | 0.0×117 / 0.2×5 / 0.5×5 / 1.0×1 |
| 零方差组比例（binary / UAR） | **96.9% / 78.1%** |
| 平均生成长度 | 166 tokens |
| 截断率 | 17.2% |
| 耗时 / 显存 | 164s（5.1s/题） / 峰值 3.65GB |

核心发现：**UAR 把有学习信号的组从 3.1% 提升到 21.9%（约 7 倍）**——研究假设的初步正向信号。失败模式分解：大量候选正文已算出接近答案（如 9.25% vs 9.2%、2.1% vs 3%）但标签缺失/不规范（解析失败占 75.8%），或量纲/计算错误（如 -5.2% vs 8%）。

## E. Smoke Test 结果（10 步 GRPO + LoRA，binary reward）

| 指标 | 数值 |
| --- | --- |
| 实际步数 | 10/10 |
| 每步耗时 | 19.2–22.4s（平均 20.5s） |
| 总训练时间 | 205s |
| 峰值显存 | **8.16GB**（48GB 卡，余量巨大） |
| GPU 利用率 | 多数 step 100%（rollout 阶段） |
| LoRA | 392 个可训练张量，**392/392 全部发生参数变化**（训练前后逐张量比对） |
| Reward Mean | 步 4、6 达 0.0625，其余步 0.0（稀疏奖励符合预期） |
| Loss | 0.0–0.0254（GRPO advantage 为零的组不产生梯度） |
| frac_reward_zero_std | 0.75–1.0（与 baseline 96.9% 一致，binary 下大部分步无梯度） |
| Checkpoint | `/root/rivermind-data/training/smoke/adapter`（LoRA adapter + tokenizer），重载推理验证 **RELOAD_DONE**（adapter 加载、生成正常，输出 4 条 dev 推理） |

## F. 正式实验预算建议（基于实测：20.5s/step、5.1s/题推理）

| 实验 | 估算时间 |
| --- | --- |
| 50 steps × 2 组（E1+E2） | ≈ 34 分钟训练 + 推理评估 |
| 100 steps × 2 组 | ≈ 68 分钟 |
| 200 steps × 2 组 | ≈ 137 分钟（≈2.3h，卡 3h 预算内可行但紧张） |
| 100 题 dev 评估（×4 候选） | ≈ 8.5 分钟 |
| 200 题 dev 评估 | ≈ 17 分钟 |

建议：先跑 100 steps × 2 组（含 100 题前后评估约 90 分钟），确认 UAR 曲线分化后决定是否加到 200 steps。

## G. 已发现问题

1. **解析成功率过低（24.2%）是当前最大瓶颈**：模型倾向于把数值写在正文而不放进 <answer> 标签，或标签内不带单位（9.22 vs 9.2%）。binary 模式下这些全计 0。正式实验前可考虑：(a) prompt 中强化标签格式示例；(b) 在 UAR 中对「正文含明显正确数值但标签缺失」保持 0 分（当前实现如此，避免奖励投机）。
2. 零方差组过多（binary 96.9%）：GRPO 在 binary 下大多数 step 无梯度（实测 loss=0）。这正是 RBDS（研究方向 2）要解决的问题，已有数据支撑。
3. 截断率 17.2%（256 completion 上限）：部分长推理被截断导致标签缺失，可考虑 max_completion_length 提至 320，代价是步时约 +20%。
4. 依赖兼容性：transformers 5.x 的 kernels 离线下载问题 → 固定 4.57.1；datasets 5.x 需配 hub 版本 → 固定 4.4.1。requirements.txt 需按实测版本 pin。
5. 单位歧义过滤比例高（train 39.4%）：受限任务牺牲了覆盖率，报告中不得宣称 full-FinQA 性能。
6. 服务器出网封锁导致 HF/GitHub 不可达：模型与数据均经本地中转或 ModelScope，正式实验无额外风险，但换实例需重走传输流程。

## H. 后续执行命令（已验证语法，待研究负责人审查后执行）

```bash
export FIN_DATA_ROOT=/root/rivermind-data
source $FIN_DATA_ROOT/venv/bin/activate
cd $FIN_DATA_ROOT/code
export HF_HUB_OFFLINE=1 HF_HOME=$FIN_DATA_ROOT/hf

# E1: binary
python -m src.train --config configs/binary.yaml \
  --data $FIN_DATA_ROOT/finqa/processed/train.jsonl \
  --output $FIN_DATA_ROOT/training/e1_binary \
  --max-steps 100 --wall-clock-minutes 70

# E2: UAR
python -m src.train --config configs/uar.yaml \
  --data $FIN_DATA_ROOT/finqa/processed/train.jsonl \
  --output $FIN_DATA_ROOT/training/e2_uar \
  --max-steps 100 --wall-clock-minutes 70

# dev 评估（各 100 题）
python -m src.evaluate --config configs/uar.yaml \
  --model $FIN_DATA_ROOT/training/e1_binary/adapter \
  --data $FIN_DATA_ROOT/finqa/processed/validation.jsonl \
  --limit 100 --samples 1 --output results/e1_dev.json
python -m src.evaluate --config configs/uar.yaml \
  --model $FIN_DATA_ROOT/training/e2_uar/adapter \
  --data $FIN_DATA_ROOT/finqa/processed/validation.jsonl \
  --limit 100 --samples 1 --output results/e2_dev.json
```

注：configs/*.yaml 的 model_name 已指向服务器本地路径 `/root/rivermind-data/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master`（离线加载）。E1/E2 均从同一基座模型新初始化，未复用 smoke checkpoint，保证公平对照。

## 附：结果文件索引

- `results/smoke_baseline.json`：32×4 baseline 完整候选输出与双奖励评分
- `results/smoke_checkpoint_reload.json`：adapter 重载验证输出
- `results/training_summary.json`：训练摘要（步耗时、显存、参数变化、奖励分布、逐步日志）
- `logs/`：setup、模型下载、smoke、训练日志
- 服务器端：`/root/rivermind-data/{code,finqa,models,training,results,logs,venv}`
