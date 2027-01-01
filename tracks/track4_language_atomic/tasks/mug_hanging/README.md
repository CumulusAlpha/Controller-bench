# T4.3 马克杯挂架

Track 4 任务 `mug_hanging` 使用 UR5e 和 Wuji Hand 2.2 右手。正式回合从正放的马克杯开始，杯柄指向世界坐标 +X。杯心在 X 为 −220 至 −180 mm、Y 为 565 至 605 mm 的矩形内按 seed 采样。每回合最多 750 个控制步，默认 15 秒。

## 场景与资产

`BackgroundSpec.home()` 提供棕色木纹四腿桌和厨房背景，桌面长宽 1.4 × 1.6 m，中心位于 (0, 0.38, 0) m。挂杯和翻杯通过 `mug_background()` 将厨房沿 Y 轴后移 0.75 m，在桌后沿与橱柜台面前沿之间留出 0.82 m。桌面、机械臂、杯架和杯子的世界坐标不变，锤钉继续使用默认间距。已生成的旧数据集保留原场景，使用新场景时重新 prepare。

- `assets/tools/mjcf/mug_tree.xml` 使用 `assets/tools/meshes/mug_tree/` 下的底座、立柱和分枝网格。杯架固定在 (0.075, 0.575, 0) m，高 365 mm，底座直径 192 mm。两层分枝距桌面 143、293 mm，采用直径 12 mm 的胶囊体碰撞。用 `draft_scripts/build_mug_tree.py` 可重建。
- `assets/tools/mjcf/mug.xml` 和 `assets/tools/meshes/mug/porcelain.stl` 是正放杯预览。杯壁和杯柄分别用 16 个盒子和 8 个胶囊体模拟，杯口及杯柄中间留空。用 `draft_scripts/build_ceramic_mug.py` 可重建。
- `assets/tools/mjcf/kitchen.xml` 和 `assets/tools/textures/walnut.png` 提供室内陈设和木纹。橱柜、窗户和绿植仅供显示。桌面、桌腿和横梁参与碰撞。

## 成功判据

四根分枝等价。将有限分枝线段转换至杯子局部坐标，检查它穿过杯柄开口平面，交点处能容纳分枝半径，允许 2 mm 接触压缩。交点到枝端中心至少 12 mm。仅靠近枝端、杯身搁在分枝上或手仍在托杯均不能通过。

`mug_handle_threaded` 检查单帧几何与速度。最终 `run_reward` 还通过 `MugContacts` 读取 Motrix 接触对，要求同一分枝接触杯柄，杯子与整台机器人、桌面、底座及其他分枝均无接触。允许杯身靠立柱。接触对证明接触存在，未测量分枝和立柱各自的承重比例。

杯心到桌面的高度减去整杯包围球半径 73 mm 后须至少为 10 mm。线速度不超过 15 mm/s，角速度不超过 0.25 rad/s。50 Hz 下持续 26 个采样点，从首个有效样本起满 0.50 秒成功，得 100 分。任一条件失效会清空连续计时。杯心低于桌面 1 mm 判掉落，普通超时 0 分，必要观测缺失标记 incomplete。

## 运行

在仓库根目录运行。渲染需要 pyproject.toml 的 tool-vision 可选依赖和 Noto Sans CJK 字体，可用 CBENCH_CJK_FONT_DIR 指定字体目录。远端使用 EGL。

```bash
out=$(mktemp -d)
mod=tracks.track4_language_atomic.tasks.mug_hanging
.venv/bin/cbench prepare track4 --task-module "$mod" --task mug_hanging --seed 7 --output-dir "$out"
PYTHONPATH="tests:src:$PYTHONPATH" .venv/bin/cbench eval track4 --task-module "$mod" \
  --dataset "$out/dataset.json" --agent fixtures.tool_agent:WaitProbe --tool-mode s0 \
  --controller hold --backend motrix --output-dir "$out/idle"
MUJOCO_GL=egl .venv/bin/python scripts/run_mug_hanging_demo.py --seed 7 --branch 3 --output-dir "$out/demo"
```

分枝 1 至 4 依次为下层 −X、下层 +X、上层 −X、上层 +X。加 `--no-video` 可只保存轨迹和验证报告。

演示前段用刚体位姿插值展示提起、转向和穿入，不计分。后段从已穿入但尚未落稳的独立初始条件启动 Motrix。脚本策略只舒展手指，杯子受重力和碰撞作用自由落稳，逐步应用正式任务的评分规则。结果写入 `release_check.json` 并标记 `diagnostic_only`。此项检查不验证机器人从桌面抓取和搬运杯子的能力。

## Motrix 验证

seed 7 的四根分枝均在释放后的第 88 步通过，耗时 1.76 秒。默认上层 −X 分枝从第 63 步连续稳定到第 88 步。正式桌面初始状态使用 WaitProbe 和 baseline_hold 静置 750 步超时，0 分，无缺测。

报告位于 `motphys:~/Controller-bench/runs/mug_hanging_7_TI0U1J/`，包括 `four_branches.json`、`final/release_check.json`、`final/trace.json`、`idle/eval_report.json` 和 `regression.log`。
