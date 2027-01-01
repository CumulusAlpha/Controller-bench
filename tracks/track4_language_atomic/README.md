# Track 4 — Single-arm manipulation

使用单臂执行语言指令。每个回合有一个物体位姿目标。默认按位姿误差和保持步数判定，具体任务还可检查接触、速度、释放或动作顺序。

- [马克杯翻转 · `mug_flipping`](tasks/mug_flipping/)
- [锤钉子 · `hammer_nail`](tasks/hammer_nail/)
- [马克杯挂架 · `mug_hanging`](tasks/mug_hanging/)
- [试管入架 · `tube_insert`](tasks/tube_insert/)
- [螺丝刀拧螺丝 · `screw_driving`](tasks/screw_driving/)
- [钥匙开锁 · `key_unlocking`](tasks/key_unlocking/)

在仓库根目录运行。准备数据和评测时均通过 `--task-module` 显式加载任务包。以下示例用静置 Agent 检查场景和评分链路。

```bash
id=mug_flipping
mod=tracks.track4_language_atomic.tasks.$id
out=$(mktemp -d)
.venv/bin/cbench prepare track4 --task-module "$mod" --task "$id" --seed 7 --output-dir "$out"
PYTHONPATH="tests${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/cbench eval track4 --task-module "$mod" \
  --dataset "$out/dataset.json" --agent fixtures.tool_agent:WaitProbe --tool-mode s0 \
  --controller hold --backend motrix --max-steps 2 --output-dir "$out/idle"
```

每项任务的 `task.py` 定义场景和判据，`policy.py` 提供脚本策略。具体适用范围见各任务说明。

## Wuji 浮动右手

`screw_driving` 和 `key_unlocking` 使用 `floating_wuji2`。在仓库内的 Wuji 2.2 模型上装配六个位置伺服关节，手部各连杆补偿重力。独立的 `wuji2` 保持原有固定手掌配置。浮动手没有机械臂，不传 `--arm` 或 `--hand`。

控制器从 `action_schema` 的 `modes.absolute_qpos` 或 `modes.delta_qpos` 读取 26 维动作顺序和单位。前三维是相对于初始安装坐标系的 XYZ 平移（米），后三个腕关节是内禀 XYZ 旋转（弧度），其余 20 维为手指关节（弧度）。`wrist_joint_names` 和 `hand_joint_names` 分别列出腕和手指。两项任务中的浮动手停在工作区外，脚本策略保持初始关节目标。

两个演示入口都保存并回读 `dataset.json`。默认运行独立的 CheckSuccess 诊断，使用 [ToolGuide](../../draft_scripts/turn_probe.py) 在 Motrix 每个子步向自由工具施加力和力矩。螺丝和锁芯都是被动件，靠接触传递扭矩。引导只在演示入口启用，常规 `cbench eval` 和脚本策略均无法调用它。加 `--hold` 可关闭引导做静置对照。请分目录保存两种回合。

- 引导记录为 `release_check.json`，标有 `diagnostic_only=true`，只验证判据。静置记录为 `result.json`。
- `scene.xml` 和 `trace.json` 记录真实仿真场景和每步状态。双视角视频隐藏手部，初态与终态的停帧不增加评分样本。渲染器只用 MuJoCo 做正向运动学，显示用副本将 SDF 换成同一网格。渲染需要 Pillow、Noto Sans CJK、imageio 和 imageio-ffmpeg，可用 `--no-video` 跳过。
- MJCF 和 STL 已放在 [assets/tools](../../assets/tools/)。如需重建，安装 manifold3d 和 trimesh，在仓库根目录运行 `.venv/bin/python draft_scripts/build_turning_assets.py`。可选的 [Blender 5 脚本](../../draft_scripts/render_household_assets.py) 使用同一对 STL 制作独立的材质特写。
