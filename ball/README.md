# Ball · N 基线与三套对照

默认模型是 **N**。运行入口只识别下表四个名字，区分大小写。所有命令从 `ball/` 执行。训练机、推理机和上位机的当前入口都是 `cd ~/ball`，各自按职责运行。

| 名称 | 同条演示的末端补齐帧 | 额外 25 维 | 损失平均维数 | 30 Hz 部署 |
|---|---|---|---:|---|
| **N** | 不计损失 | 置零 | 32 | 动态，剩余 7–13 帧，前缀 7 |
| D-Fixed | 重复末帧并计入 | 置零 | 32 | 固定，每 10 帧请求，前缀 8 |
| L-7D | 不计损失 | 置零 | 7 | 与 N 相同 |
| R20All-Ref | 重复末帧并计入 | 保留噪声与模型输出 | 32 | 与 D-Fixed 相同 |

N 是当前选择。四套都预测 20 帧，真机输出始终只有七维。N 与 L-7D 的动作损失归约分母不同。额外维度清零时，同一份七维误差在 L-7D 中的均值是 N 的 32/7 倍。这个比例不能直接换算成优化器更新倍数。D-Fixed 与 R20All-Ref 的主要差异是额外 25 维的处理。N 和 D-Fixed 同时改变了训练末端掩码和部署时序，不能从这两个版本单独归因。

## 1. 数据与训练

```text
零提前量双相机实测数据 → 源行 r / r+1 对齐 → LeRobot v2.1
 → 有限性与相机同步检查 → 20 帧同条演示窗口 → 统计量
 → 随机 RTC 前缀训练 → EMA 权重及归一化统计
```

- [接口与时间对齐](real_to_sim/direct50/README.md)规定 rad、m 两种单位和动作来源。真机数据独立于 Y 场景。[随仓库发布的真机数据](data/README.md)包含 **50 条演示、35,122 帧、100 个视频**。
- 转换器的 `valid_sample_mask` 在这批数据上有 26,175 个起点。四组都使用 `finite_sample & camera_sync`，包括空闲、末端和复位，共 35,122 个起点。归一化按起点统计状态，按 20 帧窗口统计动作，越过末帧的索引截到本条最后一帧。四组使用相同的 q01/q99。
- 训练时每个样本独立从 0 至 10 均匀抽取整数延迟。前缀保持干净，只对后续帧计算动作损失。N 和 L-7D 还会排除尾部补齐帧。例子中延迟为 4、仅余 6 帧有效动作时，N 只监督下标 4、5。D-Fixed 和 R20All-Ref 监督下标 4–19。
- π0.5 FP32，全局 batch 256，8 张 GPU，8 个加载进程，随机种子 20261216。每轮 `floor(35122 / 256) = 137` 步，共 8 轮 1,096 步，最终编号 **1095**。学习率预热 109 步，峰值 2.5e-5，余弦衰减至 2.5e-6。EMA 0.99，辅助损失系数 0，无子任务、完成头或额外平滑。

```bash
# 校验原始文件和对齐表，试读后生成数据集。已有数据集时跳过生成步骤
python3 -B data/verify.py
bash train.sh convert N --dry-run
bash train.sh convert N
bash train.sh convert N --verify-existing

# 校验训练输入，重新计算统计量，不更新模型
bash train.sh prepare N

# 仅在需要重新训练时执行
bash train.sh train N
```

默认从 `data/raw/2026-12-10` 读取真机演示，生成 `data/baseline`。训练配置名为 `pi05_ball`，数据集标识为 `local/ball`。转换器会拒绝已经提前的标签。当前训练入口锁定这批数据和统计量，训练机另有数据、加载器和底模清单。生成不同的文件时须核实来源并单独建清单，禁止覆盖既有权重或篡改摘要。新训练使用唯一运行目录，检查点写到 `$BALL_OUTPUT/<运行目录>/ckpt`，不会自动变更线上版本。N、L-7D 保留 EMA 参数与统计量，D-Fixed、R20All-Ref 还保留训练状态。

## 2. 服务与真机

上位机和推理机应使用同一次提交的脚本和配置。握手核对完整配置及源码摘要，单端更新会导致连接被拒绝。推理机先启动前台服务，看到 `BALL_RTC_READY` 后再连接。

```bash
cd ~/ball
bash serve.sh N
```

上位机按需要执行以下任一命令。前三条均不取得机械臂控制权。

```bash
cd ~/ball
# 合成图像测试 TLS、模型匹配、四次推理与前缀，无需相机或机械臂
(source .env && /usr/bin/python3 -B deploy/probe.py N)
# 仅读取 CAN 和两路相机
bash run.sh N --check-io
# 只读观察并推理 10 秒
bash run.sh N --seconds 10
# 确认工作区、控制权、相机和硬件保护后才可运动
bash run.sh N --execute
```

**停止和切换**。先在上位机按 Ctrl+C。取得控制权后，单写入线程会优先读回实测关节并发送当前位置，接管过夹爪时也保持实测开度，随后才关闭连接。它不调用急停或释放接口。确认日志 `HOLD sent` 和实际状态，若出现 `HOLD FAILED`，需按现场安全规程处理。反馈或总线故障时软件无法保证保持。再到推理机按 Ctrl+C 停止前台服务。切换时，两端都换成同一个新名称，重新从服务和只读检查开始。不要用强杀进程代替上位机退出。

```bash
# 示例，先在推理机
bash serve.sh L-7D
# 服务就绪后在上位机
bash run.sh L-7D --seconds 10
```

### 动作块如何交接

下图的动作编号均从 0 开始。假设推理在前缀用完之前返回。

```text
N / L-7D              请求 B
                         ↓
块 A     [ 0 … 6 ] [ 7 … 13 ] [ 14 … 19 ]
块 B               [ 0 …  6 ] [  7 …     ]
实际     [  A0–6 ] [ A7–13  ] [  B7 …    ]

D-Fixed / R20All-Ref     请求 B
                          ↓
块 A     [ 0 … 9 ] [ 10 … 17 ] [ 18 19 ]
块 B               [  0 …  7 ] [  8 …  ]
实际     [  A0–9 ] [ A10–17  ] [  B8 … ]
```

动态调度在没有待接入块和在途请求、剩余 7–13 帧时，以实际游标处的 7 帧发起推理。请求后推进超过 7 帧才返回会丢弃该块，继续执行可用旧尾段。余量不足 7 帧则等待耗尽，再无前缀补充。固定调度在下标 10 请求，若执行到下标 18 仍无结果，就暂停发送并等待。两种调度均不会重发整段锁定前缀。网络超时、前缀不匹配和无效数据都按故障退出。服务用 10 步去噪，归一化前缀与解码动作均校验一致性。

## 3. 工程与环境

- [profiles.json](profiles.json) 记录四份模型清单、统计量和训练源码摘要。以 [N 源码](training/base) 为公共实现，另三份只保存可审阅的差异。训练或服务启动时用 GNU patch 在独立目录复现对应版本，拒绝摘要不符的运行时。
- 训练、推理环境基于 OpenPI JAX，参考源码版本 `15a9616a00943ada6c20a0f158e3adb39df2ccac`。使用兼容的 OpenPI 虚拟环境，包括 openpi-client、LeRobot v2.1 读取器、Gemma 分词器及其授权资源。训练机验证环境为 Python 3.11、JAX/JAXlib 0.5.3、Flax 0.10.2、Orbax Checkpoint 0.11.13、Torch 2.7.1、LeRobot 0.1.0、NumPy 1.26.4、PyArrow 20.0.0。另需 Linux、Bash、GNU coreutils、patch、flock 和相应 NVIDIA 环境。
- 机器配置由本地 `.env` 用 `export` 提供。训练机配置 `BALL_PYTHON`、`BALL_BASE`、`BALL_OUTPUT`，可用 `BALL_DATASET` 指定输出。仅在自行提供输入目录并已独立完成校验时设置 `BALL_RAW`，此时跳过仓库数据清单核验。推理机设 `BALL_PYTHON`、`BALL_GPU`、`BALL_UPPER`、存储核验参数 `BALL_MOUNT`、`BALL_UUID`、`BALL_SUBVOL`。推理机持有 `deploy/server.key` 和 `deploy/server.crt`。各版本位于 `weights/<名称>/1095/`，包含 `params/`、`assets/`、`model.sha256`。服务持有前台锁，首次启动或文件身份变化时完整校验，绝不自动淘汰权重。
- 上位机使用 ROS 2 Humble、现场相机环境和 pyAgxArm。设 `BALL_GPU`、`BALL_CERT_SHA256`、`BALL_CAN_SERIAL`、`BALL_RAW_LOCK`，只安装服务器公开证书。端口默认 10125。两端模型、归一化统计、提示词、调度或协议不匹配会拒绝连接。控制脚本只在指定的机器人环境中使用。
- 离线测试用 `python3 -B -m unittest discover -s deploy`。推理机 `bash serve.sh N --check` 校验文件和加载路径，`bash serve.sh N --smoke` 使用合成输入实际推理后退出。仿真请先读 [Y 场景说明](simulation/README.md)。
- [OpenPI 许可](training/LICENSE) · [Gemma 条款](training/LICENSE_GEMMA.txt)。本项目修改了 Piper 数据、双相机输入、RTC 训练和控制逻辑。调度器保留原 Apache-2.0 版权声明。仓库不分发模型参数、私钥、现场配置或实验结果。
