# Ball · R20All-Ref 与 D-Fixed 训练和部署

**R20All-Ref 和 D-Fixed 并列首选**。每次运行一套。训练、推理服务、连通性测试和上位机共用 [profiles.json](profiles.json) 的选择规则。`preferred` 列出两套首选，`default` 指定省略模型名时使用 **R20All-Ref**。选择 **D-Fixed** 时，在各端都写明 `D-Fixed`。模型名区分大小写。以下命令均在对应机器的 `~/ball` 目录执行。

| 名称 | 同条演示的末端补齐帧 | 额外 25 维 | 损失平均维数 | 30 Hz 部署 |
|---|---|---|---:|---|
| **R20All-Ref** | 重复末帧并计入 | 保留噪声与模型输出 | 32 | 固定，每 10 帧请求，前缀 8 |
| **D-Fixed** | 重复末帧并计入 | 置零 | 32 | 固定，每 10 帧请求，前缀 8 |
| N | 不计损失 | 置零 | 32 | 动态，剩余 7–13 帧，前缀 7 |
| L-7D | 不计损失 | 置零 | 7 | 与 N 相同 |

四套都预测 20 帧，真机输出始终只有七维。两套首选的主要差异在额外 25 维的处理。需要保留这些维度的噪声与模型输出时用 R20All-Ref，需要将它们置零时用 D-Fixed。两套分别使用自己的权重和源码。

N 和 L-7D 保留为动态 RTC 对照，显式指定名称即可。额外维度清零时，同一份七维误差在 L-7D 中的均值是 N 的 32/7 倍。这个比例不能直接换算成优化器更新倍数。N 和 D-Fixed 同时改变了训练末端掩码和部署时序，不能从这两个版本单独归因。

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
bash train.sh convert --dry-run
bash train.sh convert
bash train.sh convert --verify-existing
```

四套共用转换结果，只需转换一次。选定一列后，先用 `prepare` 校验输入和统计量。仅在需要更新权重时执行 `train`。

| 训练机 | R20All-Ref | D-Fixed |
|---|---|---|
| 校验输入 | `bash train.sh prepare R20All-Ref` | `bash train.sh prepare D-Fixed` |
| 启动训练 | `bash train.sh train R20All-Ref` | `bash train.sh train D-Fixed` |
| 检查点保存间隔 | 548 步 | 1,096 步 |

默认从 `data/raw/2026-12-10` 读取真机演示，生成 `data/baseline`。训练配置名为 `pi05_ball`，数据集标识为 `local/ball`。转换器会拒绝已经提前的标签。当前训练入口锁定这批数据和统计量，训练机另有数据、加载器和底模清单。生成不同的文件时须核实来源并单独建清单，禁止覆盖既有权重或篡改摘要。新训练使用唯一运行目录，检查点写到 `$BALL_OUTPUT/<运行目录>/ckpt`，不会自动变更线上版本。N、L-7D 保留 EMA 参数与统计量，D-Fixed、R20All-Ref 还保留训练状态。

## 2. 服务与真机

上位机和推理机应使用同一次提交的脚本和配置。握手核对所选模型名、模型配置、源码与归一化摘要。两套首选的 RTC 时序相同，选错权重仍会被拒绝。先在推理机启动前台服务，看到 `BALL_RTC_READY` 后再连接。上位机只有显式使用 `--execute` 才取得控制权。

| 机器与操作 | R20All-Ref | D-Fixed |
|---|---|---|
| 推理机启动服务 | `bash serve.sh R20All-Ref` | `bash serve.sh D-Fixed` |
| 上位机用合成图像验证 TLS、模型及前缀 | `(source .env && /usr/bin/python3 -B deploy/probe.py R20All-Ref)` | `(source .env && /usr/bin/python3 -B deploy/probe.py D-Fixed)` |
| 上位机仅读取 CAN 和双相机 | `bash run.sh R20All-Ref --check-io` | `bash run.sh D-Fixed --check-io` |
| 上位机只读推理 10 秒 | `bash run.sh R20All-Ref --seconds 10` | `bash run.sh D-Fixed --seconds 10` |
| 上位机确认工作区、控制权、相机和硬件保护后执行 | `bash run.sh R20All-Ref --execute` | `bash run.sh D-Fixed --execute` |

**停止和切换**。先在上位机按 Ctrl+C。取得控制权后，单写入线程会优先读回实测关节并发送当前位置，接管过夹爪时也保持实测开度，随后才关闭连接。它不调用急停或释放接口。确认日志 `HOLD sent` 和实际状态，若出现 `HOLD FAILED`，需按现场安全规程处理。反馈或总线故障时软件无法保证保持。再到推理机按 Ctrl+C 停止前台服务。切换时，两端都换成同一个新名称，重新从服务和只读检查开始。不要用强杀进程代替上位机退出。

```bash
# 从 D-Fixed 切回 R20All-Ref，停止旧服务后在推理机运行
bash serve.sh
# 服务就绪后在上位机运行，同样省略模型名
bash run.sh --seconds 10
```

### 动作块如何交接

下图的动作编号均从 0 开始。假设推理在前缀用完之前返回。

```text
R20All-Ref / D-Fixed     请求 B
                          ↓
块 A     [ 0 … 9 ] [ 10 … 17 ] [ 18 19 ]
块 B               [  0 …  7 ] [  8 …  ]
实际     [  A0–9 ] [ A10–17  ] [  B8 … ]

N / L-7D              请求 B
                         ↓
块 A     [ 0 … 6 ] [ 7 … 13 ] [ 14 … 19 ]
块 B               [ 0 …  6 ] [  7 …     ]
实际     [  A0–6 ] [ A7–13  ] [  B7 …    ]
```

两套首选都在块 A 的下标 10 请求块 B，锁定 A10–17 作为 B0–7。发完 A17 后从 B8 接上。若此时结果仍未返回，就暂停发送并等待。

动态调度在没有待接入块和在途请求、剩余 7–13 帧时，以实际游标处的 7 帧发起推理。请求后推进超过 7 帧才返回会丢弃该块，继续执行可用旧尾段。余量不足 7 帧则等待耗尽，再无前缀补充。两种调度均不会重发整段锁定前缀。网络超时、前缀不匹配和无效数据都按故障退出。服务用 10 步去噪，归一化前缀与解码动作均校验一致性。

## 3. 工程与环境

- [profiles.json](profiles.json) 记录首选、默认值、四份模型清单、统计量和训练源码摘要。仓库以 [N 源码](training/base) 存放公共实现。启动时根据选定的模型在独立目录复现源码，两套首选分别应用 [R20All-Ref 补丁](training/R20All-Ref.patch) 或 [D-Fixed 补丁](training/D-Fixed.patch)。摘要不符时停止。
- 训练、推理环境基于 OpenPI JAX，参考源码版本 `15a9616a00943ada6c20a0f158e3adb39df2ccac`。使用兼容的 OpenPI 虚拟环境，包括 openpi-client、LeRobot v2.1 读取器、Gemma 分词器及其授权资源。训练机验证环境为 Python 3.11、JAX/JAXlib 0.5.3、Flax 0.10.2、Orbax Checkpoint 0.11.13、Torch 2.7.1、LeRobot 0.1.0、NumPy 1.26.4、PyArrow 20.0.0。另需 Linux、Bash、GNU coreutils、patch、flock 和相应 NVIDIA 环境。
- 机器配置由本地 `.env` 用 `export` 提供。训练机配置 `BALL_PYTHON`、`BALL_BASE`、`BALL_OUTPUT`，可用 `BALL_DATASET` 指定输出。仅在自行提供输入目录并已独立完成校验时设置 `BALL_RAW`，此时跳过仓库数据清单核验。推理机设 `BALL_PYTHON`、`BALL_GPU`、`BALL_UPPER`、存储核验参数 `BALL_MOUNT`、`BALL_UUID`、`BALL_SUBVOL`。推理机持有 `deploy/server.key` 和 `deploy/server.crt`。各版本位于 `weights/<名称>/1095/`，包含 `params/`、`assets/`、`model.sha256`。服务持有前台锁，首次启动或文件身份变化时完整校验，绝不自动淘汰权重。
- 上位机使用 ROS 2 Humble、现场相机环境和 pyAgxArm。设 `BALL_GPU`、`BALL_CERT_SHA256`、`BALL_CAN_SERIAL`、`BALL_RAW_LOCK`，只安装服务器公开证书。端口默认 10125。两端模型、归一化统计、提示词、调度或协议不匹配会拒绝连接。控制脚本只在指定的机器人环境中使用。
- 离线测试用 `python3 -B -m unittest discover -s deploy`。推理机 `bash serve.sh --check` 校验 R20All-Ref 文件和加载路径，`bash serve.sh --smoke` 用合成输入推理后退出。D-Fixed 对应命令为 `bash serve.sh D-Fixed --check` 和 `bash serve.sh D-Fixed --smoke`。仿真请先读 [Y 场景说明](simulation/README.md)。
- [OpenPI 许可](training/LICENSE) · [Gemma 条款](training/LICENSE_GEMMA.txt)。本项目修改了 Piper 数据、双相机输入、RTC 训练和控制逻辑。调度器保留原 Apache-2.0 版权声明。仓库不分发模型参数、私钥、现场配置或实验结果。
