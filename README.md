# SCOPE-VLA · Piper Ball

Ball 训练与部署并列首选 **R20All-Ref** 和 **D-Fixed**。两套都采用固定 RTC 10/8。省略模型名时运行 **R20All-Ref**。数据处理、π0.5 训练、推理服务、上位机控制和配套 Y 场景统一在 [ball/](ball/)。**Y 是唯一默认仿真环境**。仓库包含 50 条真机演示和独立的 50 个仿真起点。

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

| 运行名 | 用途 | 训练 | 部署 |
|---|---|---|---|
| **R20All-Ref** | 首选，省略名称时使用 | 重复末帧，保留额外 25 维噪声与模型输出，32 维平均 | 固定 10/8 |
| **D-Fixed** | 首选 | 重复末帧，额外 25 维清零，32 维平均 | 固定 10/8 |
| N | 对照 | 尾部补齐帧不计损失，额外 25 维清零，32 维平均 | 动态 RTC |
| L-7D | 对照 | 与 N 相同，仅改为七维动作损失平均 | 动态 RTC |

四套都用 50 条实测演示、30 Hz、20 帧动作块。固定 10/8 指每 10 帧请求，锁定 8 帧。动态 RTC 在剩余 7–13 帧时请求，锁定接下来 7 帧。上位机默认只读，执行真机动作需显式指定 `--execute`。

- [数据处理、训练参数、启动与切换、停止步骤](ball/README.md)
- [四份配置与摘要](ball/profiles.json) · [七维接口](ball/real_to_sim/direct50/README.md)
- [项目规则](AGENTS.md)

在各机器更新到同一次提交并配置环境后，进入 `~/ball`。每次选一列，推理机和上位机的模型名必须一致。已有对应权重时可跳过训练。

| 机器与操作 | R20All-Ref | D-Fixed |
|---|---|---|
| 训练机复核输入 | `bash train.sh prepare R20All-Ref` | `bash train.sh prepare D-Fixed` |
| 训练机启动训练 | `bash train.sh train R20All-Ref` | `bash train.sh train D-Fixed` |
| 推理机启动服务 | `bash serve.sh R20All-Ref` | `bash serve.sh D-Fixed` |
| 上位机只读推理 | `bash run.sh R20All-Ref --seconds 10` | `bash run.sh D-Fixed --seconds 10` |
| 上位机确认安全后执行 | `bash run.sh R20All-Ref --execute` | `bash run.sh D-Fixed --execute` |

停止时先在上位机按 Ctrl+C，确认已发送实测位姿保持，再停止推理机。切换时两端使用同一名称。

仓库内的数据、标定与场景资产可直接随 Git 获取。模型参数、现场配置及证书由各机器独立保管。
