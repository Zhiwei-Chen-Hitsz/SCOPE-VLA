# Y 仿真环境

从仓库的 `ball/` 目录执行下列命令。

## 先校验场景

使用 Python 3.11 或以上版本即可执行静态检查。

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
python -Bu simulation/scene.py --case E00 --preview y-preview.png
```

- 首条命令只需 NumPy 和 SciPy，覆盖清单、标定、关节映射和相机变换。
- 第二条命令以无窗口模式启动仿真，复位到 E00，保持 120 个物理步并验证两路 RGB。预览左侧为第三视角，右侧为腕部视角，各 640 × 480。省略 `--preview` 仍会检查图像。重复保存时请指定新文件名。
- 验收时检查日志中的 `Y READY` 和进程退出码。指定预览后还应得到 1280 × 480 的 PNG。不要用 `python -O`，物理脚本需要保留断言。

## 场景约定

| 项目 | 设置 |
| --- | --- |
| 场景版本 | Y，只加载 `Y.json` |
| 空间与时间 | 米，Z 轴向上，物理 240 Hz，World 渲染间隔 1/15 s |
| 初始布置 | 指定起点或默认预览姿态，盘为运动学刚体，球直径 35 mm |
| 夹爪 | 双侧各 8 N 的仿真驱动上限，PhysX 联动，12 个指垫碰撞体 |
| 接口 | 前六轴为弧度，主开度为米。真机坐标为七维绝对量，USD 为九自由度。仅在仿真边界映射一次，读回使用实际关节反馈 |

## 固定起点与预览

[起点清单](cases.jsonl) 保存 E00–E49 的初始条件。每行的 `positions` 依次为球、瓶、盘的世界坐标，单位 m。`q` 为[真机七维绝对量](../real_to_sim/direct50/README.md)，按 Y 标定映射成九自由度。`seed` 记录生成起点时使用的种子，运行时直接读取清单。

指定 `--case E00` 时，先设置机械臂位置并清零关节速度，重置三个物体的位姿及球、瓶的速度，再保持初始目标 120 步（0.5 秒）。省略 `--case` 只做 24 步标准预览。此入口检查物理与图像，不调用模型、不计算任务成功率。

![E00 初始位姿，左侧第三视角，右侧腕部](Y.png)

[场景清单](scene.sha256) 核验标定、映射、USD、接触与驱动配置、物理代码、起点清单和入口。接触参数固定使用 [physics/Y/contact.json](physics/Y/contact.json)。Y 标定的 SHA256 为 `b95512a4c9844f688bbdee06cf136d266a41ef2797670d4aa92968f6bcc63e6c`。
