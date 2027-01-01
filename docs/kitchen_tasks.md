# 双臂桌前操作任务

四个独立的 Track 5 插件共用两台 UR5e 和 Wuji Hand 2.2。每个模块名为 `tracks.track5_functional.tasks.<task_id>`。脚本策略从 STATE 观测读取公开的物体位姿、机器人关节，输出左右臂手共 52 个关节目标。

## 安装和可达性

桌面为 Z = 0，距地面 824 mm。工作台宽 1.4 m、深 0.9 m，前沿 Y = −0.165 m。两座独立立柱在桌前。UR5e 接水任务的安装面坐标为 (±0.310, −0.680, −0.100) m，其他三项为 (±0.410, −0.320, −0.200) m。其他型号按[双臂底座配置](search_arm_base.md)选择位置。机械臂朝 +Y 方向操作。

只测接近时，在仓库根目录执行以下命令。可选 `--task pan_stirring` 单独运行，或加 `--no-video` 省略视频。

```bash
out=$(mktemp -d runs/kitchen_reach_7_XXXXXX)
.venv/bin/python draft_scripts/probe_kitchen_reach.py --seed 7 --output-dir "$out"
```

每个任务在 `$out/<task_id>/reach/` 下生成 `reach.json`、`motion.json`、`dataset.json`、`scene.xml`，有视频时另存 `reach.mp4`、`side.png` 和 `near.png`。探针在 Motrix 中通过解析逆运动学和关节指令接近目标，直接从每帧的中指传感器坐标系原点量距。每对操作点都检查最后 10 个采样点，两手各自距目标中心不超过 50 mm。接水时双手从侧面接近，给指腹留出水平间距。其他任务从上方接近，主要预留竖直间距。报告另列水平偏差及上臂、前臂、腕部与台面接触的采样步。这里只覆盖选取的位置和路径，没有执行抓握或调用终局评分。

| 任务 | 采样区域 | 组数 | seed 7 最大三维距离 | 最大水平偏差 |
| --- | --- | ---: | ---: | ---: |
| pot_transport | 双把手、落锅区上方 | 2 | 49.22 mm | 1.05 mm |
| bottle_scanning | 瓶颈和扫码枪、扫码区 | 2 | 49.23 mm | 0.62 mm |
| pan_stirring | 锅柄和直柄锅铲、搅拌圆周四个方位的握持点 | 5 | 49.34 mm | 0.49 mm |
| water_filling | 杯壁和十字手轮、对准时的杯壁和十字手轮 | 2 | 46.25 mm | 46.25 mm |

旧版任务的 Motrix 记录在 `runs/kitchen_reach_7_1ImtCd/reach.json`。11 组均到达，两臂与桌面接触的采样步均为空。该结果不推断其他 seed、连续空间或任务完成率。

## 初态和判据

图片未给出的尺寸由桌面工作区估算。局部随机数由 seed 决定。控制周期 0.02 s。抓持通过实际碰撞查询检查不同手指，持物至少两指，扶锅和操作阀柄允许单指。每项阶段首次满足计 20 分，成功补至 100 分。物体原点低于桌面 40 mm 判掉落，缺少必要观测会标记为 incomplete。注册的几何检查只描述单帧，任务的完整判定还使用接触、历史和保持时间。

- **pot_transport**，预算 550 步。锅中心 X 在 ±4 mm、Y 在 −61 至 −53 mm。双手分别握住两侧，锅底最低点抬起至少 30 mm，离桌搬运期间倾角 ≤5°。锅底接触桌面，距目标 (0, 158) mm 不超过 20 mm，底面中心高度误差 ≤2 mm，稳定 26 个采样点。允许继续持锅。
- **bottle_scanning**，预算 550 步。左瓶、右扫码枪分别在 X = ±195 mm，Y 分别为 20、120 mm，各自扰动 ±5 mm。两物离桌，扫码枪局部负 X 光轴从正面打中瓶身条码，交点落在 40 × 48 mm 范围，距离 80–200 mm，法线夹角 ≤15°，连续 16 个采样点后自动扫码。
- **pan_stirring**，预算 650 步。锅中心 X 在 ±3 mm、Y 为 80 ±4 mm，锅铲斜放锅内，三块食材为独立自由刚体。左手扶锅，右手持长柄锅铲，铲面参考点在锅内半径 27–87 mm 的区域同向绕行一圈，至少两块不同食材与铲面接触且在锅坐标系中位移各 ≥20 mm。锅位移 ≤20 mm，倾角 ≤5°。失去接触或离开锅内有效区清空本圈记录，反向超过 0.015 rad 重新累计。
- **water_filling**，预算 620 步。空杯初始 XY 为 (−180, 62 ±3) mm，出水口位于 (−55, 45, 218) mm。左手至少两指持杯，杯口对准出水口下方，水平偏差 ≤18 mm、倾角 ≤5°。右手将侧方十字手轮的上辐杆向桌前拨动开阀，杯内达到 150 ±10 mL 时反向关阀。开关阀都检查右手接触，期间左手须持续持杯。洒出超过 5 mL 或杯内超过 160 mL 立即失败。关阀后等在途的水全部落下，保持对准、直立、水量合格和稳定 26 个采样点。

搬锅与接水的稳定阈值为线速度 ≤15 mm/s、角速度 ≤0.25 rad/s。26 个采样点为 0.50 秒，16 个为 0.30 秒。

## 十字水龙头与粒子水

[任务插件](../tracks/track5_functional/tasks/water_filling/task.py) 使用右侧十字手轮，绕 X 轴被动旋转 0–1.04 rad，中心位于 (180, 45, 119) mm，辐杆端球心距轴线 56 mm。开度 ≤0.045 rad 时关闭，随后流量线性增加，0.94 rad 起为 58 mL/s。杯体由 Wuji Bench D04-2 的 48 段开口模型生成，内半径 28.5 mm、高 120 mm、壁厚 3 mm、底厚 4 mm。采用普通无柄透明杯，杯壁没有刻度或目标线，150 mL 目标通过指令给出。杯壁和底部分开碰撞，手指可接触杯壁。

使用本地 `thirdparty/wuji-bench` 的 `wuji_bench.runtime.water.Water`，本次验证版本为 `c8a5d9c`。将杯子平移到 D04-2 的出水口坐标系，每 2 ms 推进 10 个 MLS-MPM 子步，将水对杯子的力和力矩传回 Motrix。每个控制步使用 D04-2 的 `volumes` 统计杯内、在途和洒出的粒子，单粒体积 0.013824 mL。流体计算域局限在出水口附近，离开网格的粒子按流失处理，未模拟桌面积水。

在已有的项目虚拟环境里安装本地 Wuji Bench 和 Warp。生成杯体网格时另需 `shapely>=2.1` 和 `manifold3d`。已生成的杯子在 `assets/tools/meshes/kitchen/d04_2_cup.stl`。底座位姿、初始关节和杯体均保存在数据集中。使用新版脚本前需重新生成旧数据集。

```bash
uv pip install -e thirdparty/wuji-bench 'warp-lang>=1.10'
out=$(mktemp -d runs/water_filling_7_XXXXXX)
.venv/bin/python draft_scripts/run_water_filling_demo.py --seed 7 --output-dir "$out"
.venv/bin/python draft_scripts/render_kitchen.py "$out" --robot
.venv/bin/python draft_scripts/run_water_filling_demo.py --seed 7 --output-dir "$out/idle" --idle --no-video
```

[脚本策略](../tracks/track5_functional/tasks/water_filling/policy.py) 从公开初态确定接近点，左掌朝向杯壁（+X），右掌朝向手轮正面（−X），两侧拇指朝上（+Z）。左手包住杯子沿桌面移动，右臂到位后保持关节目标不变，食指屈曲拨动上辐杆开阀。等待接水后右腕换位，中指随手腕下移按压后侧辐杆关阀。手指分工和手掌朝向用于脚本验证，功能判据允许右手任意手指操作。脚本使用固定的开阀动作和等待时间。实测后端为 Motrix，粒子计算使用 Warp 1.20.1 和 RTX 5080。seed 7、31、153 的初始 Y 分别约 60.94、59.07、64.96 mm，均完成接水，未验证其他流量、摩擦系数或 CPU 粒子性能。

本地验证目录为 `runs/dual_search_tWiMxM/`。UR5e 在 seed 7 第 528 步（10.56 s）通过，杯内 150.03 mL，洒出 0 mL，得分 100。完整报告为 `hold/seed7/result.json`、`hold/seed31/result.json`、`hold/seed153/result.json`。620 步静置反例在 `idle/result.json`。三个型号的两步 WaitProbe 检查在 `cli/<arm>/idle/eval_report.json`，均超时且无缺测。接近探针在 `probe/water_filling/reach/reach.json`。

双臂和立柱共同读取所选布局。接水视频的 `--robot` 模式同步显示整机与手部特写。三种机械臂在 Motrix 上分别验证了双手的四个静态参考位姿，记录在 `motrix.json`。完整接水脚本适用于 UR5e + Wuji2。

训练建议先在手轮附近练习指定开度和回零，保留手指自由度和少量腕部平移，再加入接近、持杯和流量扰动。当前 STATE 提供手指关节、指尖与阀体位姿和速度，可从阀体朝向求开度。杯内粒子数与水量只供评测使用。若要根据水位闭环关阀，需要额外的公开液面观测或带粒子渲染的相机输入。上述结果来自关节脚本，尚未训练 RL 策略。

## 直柄锅铲

炒锅和锅铲使用浅木柄、短金属套。铲杆和木柄共轴，轴线与铲面基准夹角 35°。铲头初始位置在锅心右侧 31 mm，给直杆留出越过锅沿的空间。铲面网格有三条贯通槽，碰撞仍按整片铲面计算。重建网格需额外安装 `manifold3d`（本次使用 4.0.0），加载现成资产无需安装。

直柄版本的 seed 7 可达性记录在 `runs/pan_stirring_7_etjVfI/straight/pan_stirring/reach/reach.json`。五组接近检查通过。静置预览只展示外观和支撑，未验证新版机械手抓握。用以下命令重新生成静置场景。

```bash
out=$(mktemp -d runs/pan_stirring_7_XXXXXX)
.venv/bin/python draft_scripts/run_pan_stirring_demo.py --seed 7 --output-dir "$out" --idle --no-video
```

## 仅显示物体的 CheckSuccess

本次用同版本已有的连续 Motrix 记录，双臂只在渲染时隐藏。画面显示实测接触、评分和时间，扫码光轴根据日志绘制，接水画面用 Wuji Bench 的 draw_water 渲染 water.npz 中逐步记录的粒子。结尾画面停留一秒，计时不增加。可直接重绘，不必再跑策略。

旧回放的 `scene.xml` 保留了当时的几何。搬锅任务的把手连接件现在止于锅壁中层，距内壁 2 mm，避免内壁出现银色条纹。用以下命令生成包含修复的新场景和视频。

```bash
out=$(mktemp -d runs/pot_transport_7_XXXXXX)
.venv/bin/python draft_scripts/run_pot_transport_demo.py --seed 7 --output-dir "$out"
```

扫码瓶的浅蓝色瓶身不透明度为 0.22，瓶盖、圆角白底和条纹保持不透明。标签沿半径 32 mm 的瓶身贴合，不参与碰撞。判分沿用瓶身局部 X = 33.5 mm 处的正面投影，中心高度为 93 mm。对准后，回放中的红线延伸至弧面标签，面板仍显示到判分平面的距离。可用以下命令重新生成场景和视频。

```bash
out=$(mktemp -d runs/bottle_scanning_7_XXXXXX)
.venv/bin/python draft_scripts/run_bottle_scanning_demo.py --seed 7 --output-dir "$out"
```

重绘已有记录的示例

```bash
run=runs/dual_search_tWiMxM
.venv/bin/python draft_scripts/render_kitchen.py "$run/hold/seed7"
.venv/bin/python draft_scripts/render_kitchen.py "$run/probe/water_filling/reach" --reach
```

模型和道具可用 `draft_scripts/build_kitchen.py` 重建。渲染需 MuJoCo、Pillow、imageio、imageio-ffmpeg 和 Noto Sans CJK。各插件另提供 `draft_scripts/run_<task_id>_demo.py`，参数为 `--seed`、`--output-dir`、`--no-video` 和可选 `--idle`。该入口生成新的完整轨迹，独立于可达性探针。运行 `.venv/bin/python -m pytest -q tests/test_kitchen_tasks.py` 检查场景、合成状态判据、Motrix 接近动作和开阀接水过程。
