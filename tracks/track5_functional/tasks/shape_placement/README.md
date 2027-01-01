# 双臂形状配对

Track 5 功能任务 `shape_placement`。插件为 `tracks.track5_functional.tasks.shape_placement`。运行环境为 `motphys:~/Controller-bench`。

## 任务指令

用双手将左侧的黄色五角星和绿色十字、右侧的蓝色三角形和红色六边形放入木质拼板上形状相同的凹槽。将竖放的十字和六边形翻平，倒角面朝上。对齐轮廓，让四块积木都平稳地落在各自的槽底。

英文指令在 `prompt.language_instruction`，中文在 `metadata.instruction_zh`。评测参数只保留在评测侧。

## 场景

面向电视，桌面高度为 0.76 m，尺寸为 1.38 × 1.02 m。白桌有四条独立桌腿。中央木质拼板与桌面齐平，方便推入或提起后放入。木板宽 300 mm，槽深 14 mm，每块厚 32 mm，入槽后露出 18 mm。中心指孔可用于引导。积木和槽壁均由凸棱柱拼成，保留星形和十字的凹角。

| 位置 | 积木 | 初态 | 对应槽中心 XY，单位 m |
| --- | --- | --- | --- |
| 左远 | 黄色五角星 | 平放 | −0.075, 0.155 |
| 右远 | 蓝色三角形 | 平放 | 0.075, 0.155 |
| 左近 | 绿色十字 | 竖放 | −0.075, 0.005 |
| 右近 | 红色六边形 | 竖放 | 0.075, 0.005 |

所有 seed 都包含两个竖放物体。平放块中心距桌面中线 235–280 mm，竖放块外侧面距中线约 321–354 mm。每块独立采样行方向偏置 ±2 mm、绕竖直轴旋转 ±0.045 rad。竖放块额外绕自身 Y 轴转 ±π/2，按最低顶点设置初始高度，留出 0.2 mm 沉降间隙。

两套 UR5e 采用固定双底座，`hand_mode` 为 `bimanual`。默认使用 `ur5e_wuji2`，每侧 6+20 个关节，共 52 维。可切换到 `ur5e_sharpa`，每侧 6+22 个关节，共 56 维。左右手在各自的法兰坐标系中独立配置安装旋转。演示使用关节指令，不提供双腕 EEF 模式。

- `assets/tools/mjcf/shape_placement.xml` 是运行时背景与槽板，积木由插件作为自由刚体装入。
- `assets/tools/meshes/shape_placement/` 含 STL 及对应几何定义 `pieces.json`。
- `configs/arms/ur5e.yaml` 的 `bimanual` 设置底座间距 0.82 m、Y 偏移 −0.32 m 和左右臂默认关节角。装配器和脚本策略共用该布局，任务将双臂参考系放在桌面高度。
- 运行时读取 `configs/arms/ur5e.yaml` 和 `configs/hands/` 下对应的手部配置装配机器人。演示将完整场景写在输出目录的 `scene.xml`，初始关节和物体位姿见 `trace.json` 首帧。桌面、拼板和积木的生成器是 `draft_scripts/build_shape_assets.py`。
- 数据准备和演示均可加 `--hand sharpa` 切换到 Sharpa Wave。策略按手型配置中指偏移和其余关节的弯曲角度，推星形块时 Sharpa 中指浅插 8 mm。

## 成功与分数

每个控制步 0.02 s，预算 1800 步。四块独立检查以下条件，顺序不限。

1. 上下端面外轮廓投影均在对应槽内，边线不穿过凹角，允许与形状对称性等价的转角。
2. 倒角面向上，倾角不超过 3°，底面所有外顶点与槽底的高度差不超过 1 mm。Motrix 接触查询确认积木与槽底碰撞体接触。
3. 线速度不超过 0.015 m/s，角速度不超过 0.25 rad/s。
4. 连续 16 个采样点满足条件，包括首个采样点，共 0.30 s。

每块稳定后计 25 分。任一条件失效立即撤销该块分数并重新计时，四块同时有效才成功。超时按当前状态计分。物体参考点低于 0.71 m 判掉落。必要姿态、速度或接触缺测会产生 `missing_observation`。注册的 `shape_placement_seated` 检查单帧几何与速度，完整结果由 `run_reward` 加上实际支撑接触和保持时间判定。

## 运行

在完整 Controller-bench 仓库根目录执行。生成视频使用 MuJoCo 离屏渲染、imageio 及 Noto Sans CJK 字体。传入 `--no-video` 可只运行评测。

```bash
.venv/bin/cbench prepare track5 --task-module tracks.track5_functional.tasks.shape_placement \
  --task shape_placement --seed 7 --output-dir outputs/shape_placement_seed7
.venv/bin/python scripts/run_shape_placement_demo.py --seed 7 --output-dir outputs/shape_placement_seed7
.venv/bin/python scripts/run_shape_placement_demo.py --hand sharpa --seed 7 --output-dir outputs/shape_sharpa_seed7
.venv/bin/python -m pytest -q tests/test_shape_placement.py
```

`SorterAgent` 使用固定拼板布局，`ScriptPolicy` 使用 STATE 观测和解析逆运动学。双臂错开进入中央区域。先利用中心指孔引导平放块，再推倒竖放块，重新读取其物体位置后引导入槽。全程仅发出关节目标。脚本未验证任意摆位、视觉感知或空中抓取。

## 验证记录

在 Motrix 上使用 `ur5e_sharpa` 和 `shape_placement_slide` 运行 seed 0–9，8 次获得 100 分，撤手后四块均保持入槽。seed 3 和 9 的五角星未入槽，首个子目标超时，均为 25 分。seed 7 在 17.40 s 完成，两步 WaitProbe 静置得到 0 分、超时、无缺测。报告见 `outputs/shape_sharpa_seed7/result.json` 和 `outputs/shape_sharpa_seed7/wait/eval_report.json`。

以下记录来自镜像初态调整前的版本。在 Motrix 上使用 `dual_ur5e_wuji2` 和 `shape_placement_slide` 运行 seed 0–9，10 次均为 100 分，成功时间 17.36–17.40 s。seed 7 在 4.66、7.62、14.36、17.38 s 分别达到 25、50、75、100 分。终局后另执行 132 步撤手，四块仍在槽内。报告见 `outputs/assembled_shape_seed7/result.json`。

seed 7 的 Wuji 和 Sharpa 组合均用 WaitProbe 与 hold 静置 2 步，得到有效超时、0 分，无缺测。报告见 `outputs/assembled_shape_seed7/wait/eval_report.json` 和 `outputs/assembled_sharpa_seed7/wait/eval_report.json`。
