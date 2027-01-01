# Track 4 · 试管入架

任务 ID 为 `tube_insert`，通过 `--task-module tracks.track4_language_atomic.tasks.tube_insert` 加载。机器人为 UR5e 和 Wuji Hand 2.2 右手。每回合有 750 个控制步，默认 50 Hz，共 15 秒。

## 指令与孔位

seed 7 的指令可译为「拿起工作台上平放的带盖 50 mL 试管，管底朝下，插到蓝色试管架第 2 排第 1 列的大孔中。站在机械臂底座一侧面向试管架，只数大孔，从近到远数排，从左到右数列。保持管盖朝上，让管底落在底板上并稳定下来。」

数据集的英文指令写入 `prompt.language_instruction`，行列从 1 开始。沿世界 +Y 看，+X 是右侧。以物理布局的两排五列编号，不计夹在大孔之间的 18 个小孔。下表给出可复现实例，单元格是 seed。

| 位置 | 第 1 列 | 第 2 列 | 第 3 列 | 第 4 列 | 第 5 列 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 2 排，远 | 7 | 0 | 9 | 17 | 5 |
| 第 1 排，近 | 2 | 14 | 1 | 3 | 13 |

局部随机数生成器先等概率选择一个大孔，再采样水平朝向偏角 ±0.20 rad 和管底坐标。X 范围为 −198 至 −158 mm，Y 为 450 至 500 mm。放平时轴线略向管盖倾起以适应直径差。试管质量设为 18 g。架子固定，桌面高 774 mm，底板支撑面高 780 mm，顶板范围为 830–834 mm。

## 判定

DexBioLab 的 Shadow-Tube-Insert 使用管底 XY 距离与高度窗口。本任务从桌面平放开始，只有下列条件同时连续满足 26 个控制样本才记 100 分。首尾间隔为 0.50 秒。允许手持续接触，绕管轴的朝向不限。

- 盖朝上，倾角不超过 3°。对指定大孔的 29 条边，分别检查顶板上下两面处的椭圆截面，容许 0.08 mm 接触压缩。居中竖直时最小径向余量约 0.912 mm。
- 管底中心相对底板的高度误差不超过 1 mm。Motrix 必须检测到管身圆柱与底板的实际接触。
- 线速度不超过 15 mm/s，角速度不超过 0.25 rad/s。

注册函数 `tube_in_requested_slot` 检查单帧几何和速度。`TubeSupport` 提供接触信号，`run_reward` 负责联合判定和连续计时。错孔、未插到底、失去接触或移动过快会重置计时。管底低于桌面 5 mm 判掉落。掉落与超时均为 0 分。缺失位姿、速度或接触查询会产生 `missing_observation`，成功和分数为空。

## 资产与碰撞

来源为 DexBioLab 版本 `912acf0` 的 `assets/mjcf/misc/simple_table.xml`、`assets/mjcf/object/centrifuge_50ml.xml` 和 `centrifuge_10slot.gen.xml`，以及对应 STL、OBJ。迁移至 `assets/tools/mjcf/dexbiolab/` 和 `assets/tools/meshes/dexbiolab/`，源 MJCF 的网格引用已改为仓库内相对路径。运行时不依赖 DexBioLab。

- `assets/tools/mjcf/tube.xml` 是任务试管的独立预览。实际回合从同一个 ObjectSpec 组装。两个视觉网格不参与碰撞。单一刚体只有管身和管盖两个同轴圆柱，半径分别为 14 和 17.54 mm。盖的碰撞体向下包住螺纹。无 SDF、凸分解或独立盖关节。圆柱近似会使锥形管尖比视觉模型更早碰到孔缘。
- `assets/tools/mjcf/tube_lab.xml` 包含工作台、试管架和实验室背景。工作台使用原桌架和台面尺寸，调整材质、滚动摩擦和碰撞面。桌上设备有碰撞，远处柜体及瓶子仅作布景。
- 架子顶板的内壁由视觉 OBJ 的实际孔缘逐边生成，板厚 4 mm。其余板面用窄盒填充，下方仅保留四根立柱和 3 mm 底板。十个大孔共 290 个内壁面的方向与位置有网格回归测试。极端撞击仍可能产生瞬时接触压缩，不能从居中释放推断任意姿态都可插入。
- 修改资产后可运行 `.venv/bin/python draft_scripts/build_tube_lab.py`，重建米制网格和两个独立 MJCF。

## 复现

在 `motphys:~/Controller-bench` 根目录执行。视频使用 MuJoCo EGL 逐帧渲染、Pillow、imageio 和 imageio-ffmpeg。中文字体默认读取系统 Noto Sans CJK，可通过 `CBENCH_CJK_FONT_DIR` 指定目录。无渲染环境时可加 `--no-video`。

```bash
out=outputs/tube_insert_seed7
.venv/bin/python scripts/run_tube_insert_demo.py --seed 7 --output-dir "$out"
.venv/bin/cbench prepare track4 --task-module tracks.track4_language_atomic.tasks.tube_insert \
  --task tube_insert --seed 7 --output-dir "$out/idle"
PYTHONPATH="tests:src${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/cbench eval track4 \
  --task-module tracks.track4_language_atomic.tasks.tube_insert --dataset "$out/idle/dataset.json" \
  --agent fixtures.tool_agent:WaitProbe --tool-mode s0 --controller hold \
  --backend motrix --max-steps 750 --output-dir "$out/idle"
.venv/bin/python -m pytest tests/test_tube_insert.py
```

## 验证记录

- `outputs/tube_insert_seed7/dataset.json` 保存平放初态。视频前段用引导轨迹展示提起、转正和对孔，不计分。后段在独立回合中从孔口上方 7 mm 静止释放，试管由 Motrix 重力和接触动力学推动。S0 脚本 `tube_insert_hold` 根据本体观测保持机械臂和手指关节，未执行抓取。视频结尾用最后一次采样的位姿切换观察角度。
- seed 7 的 `release_check.json` 和 `trace.json` 记录第 10 至 35 步连续稳定，仿真时间 0.70 s 时通过。`ten_slots.json` 记录上表 10 个 seed 的居中释放，各成功一次。这里只验证判据和释放可达性，不报告从平放抓取的成功率。
- `idle/eval_report.json` 记录 seed 7 的 WaitProbe 加 hold，750 步超时，0 分，API 有效且无缺失信号。另测横向偏移 8 mm 被顶板挡住、偏移 36 mm 落入邻孔，均未通过。
- `regression.log` 记录本任务、任务插件、运行时、评测管理器和两个臂手回归模块，共 95 项通过。
