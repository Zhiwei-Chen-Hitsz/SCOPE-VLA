# SCOPE-VLA · Piper Ball

当前 Ball 任务以 **N** 为基线。数据处理、π0.5 训练、推理服务、上位机控制和配套 Y 场景统一在 [ball/](ball/)。**Y 是唯一默认仿真环境**。仓库包含 50 条真机演示和独立的 50 个仿真起点。

![Y 场景 E00 双相机渲染，左侧第三视角，右侧腕部](ball/simulation/Y.png)

## 从数据开始

在仓库根目录使用 Python 3.11 或更高版本检查数据与场景。

```bash
python3 -B ball/data/verify.py
python3 -B ball/simulation/check.py
```

- [真机原始数据与训练对齐表](ball/data/README.md) · [文件校验清单](ball/data/manifest.json)
- [Y 仿真环境](ball/simulation/README.md) · [固定起点 E00–E49](ball/simulation/cases.jsonl)

## 训练与部署

| 运行名 | 训练与部署 |
|---|---|
| **N** | 尾部损失掩码，补齐维清零，32 维平均，动态 RTC |
| D-Fixed | 重复末帧，补齐维清零，固定 10/8 |
| L-7D | 与 N 相同，仅改为七维动作损失平均 |
| R20All-Ref | 重复末帧，保留额外维噪声，固定 10/8 |

四套都用 50 条实测演示、30 Hz、20 帧动作块。动态 RTC 在剩余 7–13 帧时请求，锁定接下来 7 帧。固定 10/8 指每 10 帧请求，锁定 8 帧。服务与上位机均默认 N，执行真机动作需显式指定 `--execute`。

- [数据处理、训练参数、启动与切换、停止步骤](ball/README.md)
- [四份配置与摘要](ball/profiles.json) · [七维接口](ball/real_to_sim/direct50/README.md)
- [项目规则](AGENTS.md)

在已配置好各自环境的机器上，进入 `~/ball` 后使用对应命令。

| 机器 | 命令 | 用途 |
|---|---|---|
| 训练机 | `bash train.sh prepare N` | 复核训练输入和归一化统计 |
| 推理机 | `bash serve.sh N` | 加载服务，等待就绪 |
| 上位机 | `bash run.sh N --seconds 10` | 仅读取与推理，不下发 |
| 上位机 | `bash run.sh N --execute` | 显式接管并执行 |

停止时先在上位机按 Ctrl+C，确认已发送实测位姿保持，再停止推理机。切换时两端使用同一名称。

仓库内的数据、标定与场景资产可直接随 Git 获取。模型参数、现场配置及证书由各机器独立保管。
