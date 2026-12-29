# Ball 真机演示

这批数据来自 2026 年 12 月 10 日的 50 条真机采集，编号 0–49。两套首选 R20All-Ref、D-Fixed 与对照 N、L-7D 共用相同的输入。任务是把绿盘上的小球放进白瓶。仿真起点另见 [Y 场景](../simulation/README.md)，两种编号没有逐条配对关系。

## 从采集到训练

| 环节 | 数量 | 读取方式 |
|---|---:|---|
| 采集 | 50 条演示，100 个视频 | 第三视角与腕部各一路，640 × 480，视频无音轨 |
| 采集侧合并表 | 35,425 行 | 每条演示各自的 `robot/merged.hdf5` |
| 训练对齐表 | 35,067 行 | 按清单中的首尾行截取，两个边界均包含 |
| 训练输出 | 35,122 帧 | 30 Hz 等间隔重采样，按最近时刻取状态，再取下一源行的实测动作 |

原始时间戳有间隔波动。重采样可能重复使用或跳过源行，因此输出帧数可以超过对齐表的行数。训练掩码、归一化和窗口定义见 [训练说明](../README.md)。

以 [第 0 条演示](raw/2026-12-10/0/) 为例，合并表有 602 行。训练对齐表从原始行 1 取到 595，共 595 行。重采样后输出 596 帧。如果某帧匹配了对齐表第 100 行，状态来自采集表第 101 行，动作来自第 102 行。所有行号均从 0 开始。

## 每条演示的文件

| 路径 | 内容 |
|---|---|
| `robot/merged_raw.hdf5` | 设备原始记录 |
| `robot/merged.hdf5` | 采集侧合并表，保留完整时间轴 |
| `video/cam_third.mp4`、`video/cam_wrist.mp4` | 原始视频，两张表共用 |
| `.complete`、`quality_report.json` | 采集完成标记和质量报告 |
| `aligned/merged.hdf5`、`aligned/quality_report.json` | 训练用对齐表与质量报告。表内 `provenance` 提供回查原始行的索引 |

两份采集 HDF5、训练对齐 HDF5 和两路视频均按原文件字节保存。质量报告中的相机路径改为相对路径。[清单](manifest.json) 记录每个发布文件的 SHA256、两份报告修改前的摘要、源行范围和输出帧数。转换时读取对齐表及其报告，所有数据均在本地读取。

## 复核和转换

在 `ball/` 下运行。首条命令只需 Python 3.11 及以上版本，其余命令使用[训练环境](../README.md)。

```bash
python3 -B data/verify.py
bash train.sh convert --dry-run
bash train.sh convert
bash train.sh convert --verify-existing
```

- `convert` 默认校验全部 400 个文件，随后写入新目录 `data/baseline`。若已生成数据集，跳过第三条命令。已有目录不会被覆盖。
- `--verify-existing` 只读比对现有 LeRobot 数据集。逐行检查七维状态与动作、源行号、时间戳、掩码和相机帧索引，解码全部输出视频并抽查首、中、尾画面。可通过 `BALL_DATASET` 指定已有目录。
- 数据只需转换一次。随后按所选模型执行 `bash train.sh prepare R20All-Ref` 或 `bash train.sh prepare D-Fixed`，重算起点和归一化统计，核对 [profiles.json](../profiles.json) 的摘要。`bash train.sh prepare` 默认选择 R20All-Ref。该步骤不启动模型训练。
