# Y 仿真环境文件清单

[仓库](https://github.com/Zhiwei-Chen-Hitsz/SCOPE-VLA) · 分支 `main` · 首次提交 16 个文件

| 序号 | 仓库相对路径 | 用途 |
| ---: | --- | --- |
| 1 | [`.gitattributes`](.gitattributes) | 固定检出换行规则，保留 USD、映射和冻结物理文件的原始字节。 |
| 2 | [`.gitignore`](.gitignore) | 只放行首版的 16 个文件，屏蔽未定稿目录和运行产物。 |
| 3 | [`FILES.md`](FILES.md) | 逐文件用途、版本来源和校验范围。 |
| 4 | [`README.md`](README.md) | 安装、启动、双视角预览与验收步骤。 |
| 5 | [`real_to_sim/direct50/Y.json`](real_to_sim/direct50/Y.json) | Y 的基座位姿、双相机标定、关节顺序、零偏与主开度曲线。 |
| 6 | [`real_to_sim/direct50/mapper.py`](real_to_sim/direct50/mapper.py) | 七维绝对关节量与九维 USD 关节量之间的映射。 |
| 7 | [`simulation/assets/PiperBall_anchor.usd`](simulation/assets/PiperBall_anchor.usd) | 独立 USD 场景，含机械臂、夹爪、桌面、物体、相机与灯光。 |
| 8 | [`simulation/check.py`](simulation/check.py) | 启动前核对固定路径、Y 配置摘要和运行文件清单。 |
| 9 | [`simulation/physics/X/contact.json`](simulation/physics/X/contact.json) | 指垫扭转接触半径及接触模式，保留源参数目录名。 |
| 10 | [`simulation/physics/load.json`](simulation/physics/load.json) | 球直径、单指力上限及驱动刚度、阻尼四项参数。 |
| 11 | [`simulation/physics/pad_physics.py`](simulation/physics/pad_physics.py) | 对 12 个指垫碰撞体应用源接触参数。 |
| 12 | [`simulation/physics/rigid_grip.py`](simulation/physics/rigid_grip.py) | 设置双指刚性联动和对称滑块约束。 |
| 13 | [`simulation/requirements.txt`](simulation/requirements.txt) | Isaac Sim、NumPy、SciPy 和 Pillow 版本。 |
| 14 | [`simulation/scene.py`](simulation/scene.py) | 独立搭建入口，加载 USD、应用 Y 配置、验证物理并渲染两路 RGB。 |
| 15 | [`simulation/scene.sha256`](simulation/scene.sha256) | 8 个场景运行文件的 SHA256，路径相对于仓库根目录。 |
| 16 | [`simulation/test_y.py`](simulation/test_y.py) | 5 项 CPU 测试，包含标定损坏、非法输入和接触偏移检查。 |

## 来源与处理

使用 `current_sim → YDefault_20261225` 的校验入口核对了挂载、采集和闭环两份冻结清单。两个入口的 `Y.json`、`original.txt`、`rigid_grip.py`、`pad_physics.py`、`contact.json` 及原始 `load.json` 逐字节一致。Y 配置、映射器、USD、两个物理脚本和接触配置按源文件原样保留。

- `load.json` 只保留 `diameter_m`、`finger_max_N`、`kp_N_m`、`kd_Ns_m`。原标定的样本、拟合统计与评测指标未打包。
- `scene.py` 从冻结的初始化流程中提取相机变换、初始摆放、物理设置和关节增益。仅保留初始化所需的三个位置，不包含案例表、动作序列、模型选择、评分或任务队列。
- USD 的生成注释保留了原始制作路径。加载使用仓库内文件，无需在本机创建该路径。
- 运行检查使用场景初始状态，未加载模型或执行抓取任务。双路预览由命令按需生成。

## 版本指纹

以下为取材时的源文件 SHA256。原始清单包含未发布的实验文件名，仅记录其摘要。检出后的文件按 [scene.sha256](simulation/scene.sha256) 核对。

| 来源 | SHA256 |
| --- | --- |
| Y.json | `b95512a4c9844f688bbdee06cf136d266a41ef2797670d4aa92968f6bcc63e6c` |
| PiperBall_anchor.usd | `4aac20b86531411729d44af70a19eb74ddb8d1757f77b11fe26661f271881c42` |
| current_sim/scene.sha256 | `46c79faa20a5d199fa2462dfac48657559ad46ef7272a9c6a165941936c265d5` |
| collection/sources.sha | `7c2eb75acdaab2621fada6228471e60fb07f71f834f4541adb85b22a138fc886` |
| closed_loop/frozen.sha | `a783421da124b25989f33d0380aa0e5eb19cc56464bcd00fec47274a5bc6e352` |
| 原始 load.json | `7f7e5251bea5916bd928feeebcb2b8cb841f8aab47c8ee673ccc272168e42393` |
| 初始位置来源 contour/config.npz | `05c70287914f6bf5d084d8dd15a0bcb93761dc335a18abdd6245c3193ca0681c` |
