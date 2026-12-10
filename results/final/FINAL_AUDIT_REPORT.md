# FinGRPO-Lite Final Audit Report（项目结项报告）

日期：2026-12-10。这是 Phase 6（最终审计与结项）的总结文件，为任务书 §12 要求的十项交付提供索引。

## 1. Final Audit Report（本文件）

全部指标重算与口径审计：`results/final/metric_audit.md`（9 节）；机器可读明细：`results/final/audit_detail.json`；核验指标表：`results/final/verified_metrics.csv`。审计结论：主报告数字与原始数据一致，无数据错误；4 处口径已写明（joint 分母、FP 条件口径、覆盖率双口径、CGER 触发≠有效梯度）；1 处新发现已披露（官方 FinQA train/dev 197 个文档重叠）。

## 2. 最终项目结构

```
README.md / README_CN.md          # 双语 README（禁用表述已清除）
PROJECT.md                        # 项目总览（Phase 6 结项状态已更新）
docs/
  TECHNICAL_REPORT.md             # 19 章英文技术报告
  counterfactual_data_card.md     # 反事实数据卡（含语义限制披露）
  INTERVIEW_GUIDE_CN.md           # 求职深挖指南（19 知识点 + 三版本介绍 + 25 题）
  RESUME_BULLETS.md               # 中英五岗位简历素材（含禁用表述自查）
  assets/fig01-fig12*.svg         # 12 张审计数字图表
demo/
  run_demo.py + cases/*.json      # 推理 Demo（5 个真实案例含 2 个失败案例）
  README.md
results/final/                    # 本阶段新增
  metric_audit.md / audit_detail.json / verified_metrics.csv
  cf_cases.json                   # 18 个可人工复核反事实案例
  SHA256SUMS.txt                  # 258 个交付文件哈希清单
src/ configs/ scripts/ tests/     # 源码（含 final_audit.py / build_final_figures.py / make_demo_cases.py / extract_cf_cases.py）
results/                          # 全部历史报告、逐样本预测、评估 JSON、训练 summary、adapter ×3
data/                             # grounded manifest + JSONL 数据包（finqa_raw 本地保留不入库）
```

## 3. Verified Metrics

见 `results/final/verified_metrics.csv` 与 `metric_audit.md`。核心数字：P0→P1 执行准确率 0%→53.4%（88 条 grounded dev，McNemar p≈1.4e-14，合法引用率 98.9%）；P2/P3 均 54.5%、配对差异全 0、补全 96.6% 相同；E0-E4 直接回答全部 4.0%；E4 UAR 均分 +0.030、CI [-0.011, +0.070] 含零；CGER 分级奖励 3/480、离线重评分差异 1/88。

## 4. Held-out Test Results

**未执行**（条件不满足）：GPU 实例已停止；预算台账 178.6/180 分钟（求和口径），实际剩余约 1.4 分钟，低于 Phase 6 的 25 分钟上限。按任务书不开新实例、不租赁。冻结协议、测试数据构造与评估的可复现命令已写入 `docs/TECHNICAL_REPORT.md` §18。**所有准确率结论均限于 dev 子集**。

## 5. 最终模型路径

- 本地（已随项目保存，不依赖云实例）：
  - `results/phase5_p1_sft_adapter/`（P1 SFT，**推荐默认 checkpoint**）
  - `results/phase5_p2_binary_adapter/`
  - `results/phase5_p3_cger_adapter/`
- 云端（实例释放后不可用）：`/root/rivermind-data/phase5/{p1_sft,p2_binary_exec,p3_cger}/adapter`——与本地为同一份，完整性由 SHA256 清单核验。
- 加载方式：`demo/run_demo.py --model <Qwen2.5-1.5B-Instruct> --adapter results/phase5_p1_sft_adapter`。

## 6. 项目总 GPU 用量

178.6 分钟（逐次运行求和，明细见 `metric_audit.md` §7）：Phase 1-2 共 17.7（smoke 3.4 + 评估 14.3）、Phase 3-4 共 133.6（训练 85.4 + 评估 48.2）、Phase 5 共 27.2（训练 10.6 + 评估 16.7）。E1/E2 并行使墙钟约 158 分钟。峰值显存 9.0GB。

## 7. 全部测试结果

远程服务器 68/68 通过。本地 Windows 67 通过 + 1 个沙箱临时目录权限错误（`test_data.py::test_split_ids_and_sampling`，环境问题非代码问题）。68 项 = 解析器/奖励/硬负例/反事实/程序执行/证据绑定/泄漏检查（49 旧 + 19 新）。

## 8. 已知局限（引用本项目时必须附带）

1. 仅 dev 结果（n=100 / n=88）、单种子，无 test 成绩（预算耗尽，见 §4）。
2. FinQA 选择性子集（train 全集覆盖 8.2%），不构成 full-FinQA 性能。
3. 官方 train/dev 文档重叠 197 个（跨划分泄漏风险，官方划分固有）。
4. CGER vs Binary-Exec 本预算不可判定；GRPO rollout 未持久化（流程缺陷已记录）。
5. 证据绑定为位置级非语义级；反事实验证为程序自动检查，非专家人工审核。
6. 单一模型家族/规模（Qwen2.5-1.5B，LoRA-only）。

## 9. 本地备份路径

关键产物（源码 + 数据包 + 3 个 adapter + 全部结果）已在项目目录 `D:\MyDesktop\学习\大三上个人文件\FinReason-GRPO-Lite` 完整存在（约 679MB，其中 adapter 3×86MB）。按用户协作偏好，盘外备份由用户自行执行，建议命令（Git Bash）：

```bash
robocopy "D:\MyDesktop\学习\大三上个人文件\FinReason-GRPO-Lite" "D:\Backup\FinGRPO-Lite-final" /E /XJ /XF FinGRPO-Lite-source.zip .ssh_run.py .ssh_bg.py .ssh_long.py .sftp_upload.py .stream_upload.py /XD .workbuddy .pytest_cache .pytest_tmp data\finqa_raw
```

排除项：运维脚本（.ssh_*/.sftp*/.stream*，含主机与端口信息，非密钥）、第三方原始数据（MIT 可再分发但无需备份）、缓存。备份后可用 `results/final/SHA256SUMS.txt` 校验完整性（258 个文件）。

**敏感文件检查**：密钥扫描通过——仓库源码无密码/API key/私钥；SSH 辅助脚本仅含主机/端口/用户名（密钥认证），已加入 .gitignore 并从备份/发布中排除；`data/finqa_raw`（第三方数据）与虚拟环境不在交付清单。**未打包任何 SSH 密码、API key、私钥、venv 或无关模型缓存。**

## 10. 项目结项建议

**按计划结项**。理由：(a) 主问题已有带对照的完整答案——奖励塑形改善信号不改善准确率，输出表示（grounded program + 微量 SFT）才是小预算下的决定性杠杆；(b) CGER vs Binary 的进一步区分需要数百步训练与新预算，属新研究；(c) 全部产物可复现、可审计、可展示（技术报告/README/Demo/图表齐备）。后续若重启，唯一高性价比延长项是把 P1 SFT 扩至全量可转换样本并在冻结协议下完成 held-out test 评估。

发布检查清单（公开仓库前）：核对 FinQA（MIT）与 Qwen2.5（Apache 2.0）再分发条款 → 重跑密钥扫描 → 用户确认后手动推送；模型权重发布与否由所有者决定。GPU 计算任务已全部停止，未释放实例、未删除持久化数据、未自动发布。
