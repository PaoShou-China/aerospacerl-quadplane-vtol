# experiments/

当前研究项目的实验执行目录。共享 Benchmark（`https://github.com/PaoShou-China/aerospace-rl-benchmark`）是**外部基础设施**：不要复制其环境、算法、PPO 实现、传统 GNC 控制器或基线代码。

```text
experiments/
├── configs/                # 研究侧配置文件（含 example_config.yaml 样例）
├── scripts/                # 轻量入口与校验脚本（含 check_template.py）
├── results/                # 每个实验一组不可覆盖的运行记录
├── analysis/               # 读取已保存原始数据的统计与绘图脚本
└── manifest.schema.json    # manifest.json 必填字段 JSON Schema
```

## 运行目录结构

```text
results/EXP-001/
├── RUN-001/
│   ├── manifest.json    # 必填元数据
│   ├── config.yaml      # 本次运行实际配置
│   ├── metrics.json     # 评价指标（均值与波动）
│   ├── run.log          # 完整运行日志
│   ├── checkpoint/      # 按冻结协议选定检查点
│   ├── raw_data/        # 聚合前的原始数据
│   ├── figures/         # 由本次运行生成的图
│   └── report.md        # 目的、结果、异常说明
├── RUN-002/
└── summary.md           # 该实验的汇总与结论
```

## 规则

1. 每次运行使用唯一、不可覆盖的 Run ID；即使配置相同也不得覆盖历史运行。
2. `manifest.json` 必须记录 Benchmark Commit、研究代码 Commit、配置、随机种子、硬件、软件版本与协议版本。
3. 大型检查点、原始轨迹和训练数据可存放于外部存储，但必须在 manifest 中记录位置与完整性校验值。
4. 不得使用测试集调参或做模型选择。
5. 失败运行必须保留，并在 `research/FAILURE_ANALYSIS.md` 中分析。
6. 新增机制应可配置、可关闭；关闭时 Benchmark 行为必须与原始实现一致。
7. 对共享基础设施的任何修改都应记录其测试与对其他任务的影响。
