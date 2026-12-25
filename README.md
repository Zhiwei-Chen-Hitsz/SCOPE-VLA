# SCOPE-VLA · Piper Ball

本次发布只包含 **Isaac Sim 中的 Y 仿真环境**。运行入口会加载机械臂、带硅胶指垫的夹爪、桌面、球、盘和瓶子，应用标定与物理参数，并检查第三视角和腕部相机。无需权重、数据集、策略服务或真机连接。

[逐文件清单与来源](FILES.md) · [场景 SHA256 清单](simulation/scene.sha256)

## 先校验场景

在仓库根目录使用 Python 3.11 或以上版本即可执行静态检查。

```bash
python3 -B simulation/check.py
```

输出须包含 `Y OK`。校验失败时停止，重新核对文件和版本。不要用其他场景补齐缺失文件。单独打开 USD 只能看到基础几何和初始属性，运行时还需应用 Y 的基座、双相机、夹爪联动、接触和驱动设置。

## 准备运行环境

实测环境为 Ubuntu 24.04、Python 3.11、Isaac Sim 5.1.0.0、PyTorch 2.7.0+cu128 和 NVIDIA RTX 显卡。已有匹配环境时可直接运行下一节。新机器可在独立环境按以下步骤安装，需能够访问 PyTorch 和 NVIDIA 的包索引。按 NVIDIA 安装程序提示查看许可条款。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.0+cu128 torchvision==0.22.0+cu128
python -m pip install -r simulation/requirements.txt
python -m pip check
```

## 验证并预览

```bash
python -B simulation/test_y.py -v
python -Bu simulation/scene.py --preview y-preview.png
```

- 首条命令只需 NumPy 和 SciPy，覆盖清单、标定、关节映射和相机变换。
- 第二条命令以无窗口模式启动仿真，运行 24 个物理步并验证两路 RGB。预览左侧为第三视角，右侧为腕部视角，各 640 × 480。省略 `--preview` 仍会检查图像。重复保存时请指定新文件名。
- 验收时检查日志中的 `Y READY` 和进程退出码。指定预览后还应得到 1280 × 480 的 PNG。不要用 `python -O`，物理脚本需要保留断言。

本次在现有环境中用独立的文件副本跑通了上述检查，输出如下。

```text
Y READY | steps=24 | views=2x640x480 | ball_z_m=0.022500 | measured_dofs=7
```

## 场景约定

| 项目 | 设置 |
| --- | --- |
| 场景版本 | `YDefault_20261225`，只加载 `Y.json` |
| 空间与时间 | 米，Z 轴向上，物理 240 Hz，World 渲染间隔 1/15 s |
| 初始布置 | 源场景初始化的 `coords(3)`，盘为运动学刚体，球直径 35 mm |
| 夹爪 | 双侧各 8 N 的仿真驱动上限，PhysX 联动，12 个指垫碰撞体 |
| 接口 | 前六轴为弧度，主开度为米。真机坐标为七维绝对量，USD 为九自由度。仅在仿真边界映射一次，读回使用实际关节反馈 |

`simulation/physics/X/contact.json` 中的 `X` 是原接触参数的历史标识。冻结的指垫脚本会检查这个目录名，运行时可能打印 `CONTACT_ONLY X`。仓库只提供 Y 的映射及配套物理文件，没有备用场景选择逻辑。

## 提交范围

仓库根目录的 `.gitignore` 以文件清单限制本次提交。训练、采集、推理、评测、实验输出、硬件控制及机器配置均未纳入。完整工作区的项目规则和操作入口仍以本地 `AGENTS.md`、`Y_DEFAULT.md` 和 `real_to_sim/direct50/README.md` 为准。
