# 按手腕位姿搜索双臂安装位置

[搜索脚本](../scripts/search_arm_base.py) 用同一组手腕位姿为每种臂手组合离线搜索。左右臂的型号相同，底座关于世界坐标系的 YZ 平面对称，安装点为 `(-D/2, Y, Z)` 和 `(+D/2, Y, Z)`。D 是完整间距。保持机械臂配置中的左右偏航角。接水任务的桌面为 Z = 0，机器人向 +Y 操作。

## 使用方法

在仓库根目录运行。离线计算需要 MuJoCo，可通过项目的 `tool-vision` 可选依赖安装。评测读取已保存的数据集，不调用搜索脚本。

```bash
# 预览所有已配置的臂手组合，保留原 YAML
.venv/bin/python scripts/search_arm_base.py --task water_filling --hand wuji2 --dry-run

# 为三个型号保存布局
.venv/bin/python scripts/search_arm_base.py --task water_filling --hand wuji2 \
  --arm ur5e kuka_iiwa_14 flexiv_rizon4

# 给定单侧手腕位姿，验证特定间距与安装高度
.venv/bin/python scripts/search_arm_base.py --task water_filling --arm ur5e \
  --right 0.236 -0.0665 0.132 0.5 0.5 -0.5 0.5 \
  --spacing 0.70 0.82 0.94 --y -0.60 -0.70 -0.80 --z -0.20 --no-refine --dry-run
```

- `--arm all` 是默认值。工具取左右手 `arm_mounts` 中同时存在且有臂配置文件的型号。新型号需要提供双臂装配配置、左右安装变换和支持的旋转关节链。无需在搜索脚本中列举型号。
- `--poses` 接受命名关键帧，默认读 [configs/hand_poses/wuji2/water_filling.yaml](../configs/hand_poses/wuji2/water_filling.yaml) 这样的文件。每帧可有 `left`、`right` 或两者。值为 `[x, y, z, qw, qx, qy, qz]`，位置单位米，姿态使用单位四元数。目标是手配置的 `eef_body` 的世界位姿。若输入来自浮动手根节点，先用手模型正运动学换算到 `eef_body`。手指沿用配置默认角度。单侧输入只验证指定手腕的可达性，另一臂在默认姿态参与碰撞检查。
- 以 `--seed`（默认 7）构建 Track 5 场景。外部任务用 `--task-module` 加载。对于尚未实现的任务，可以用新任务名和手腕位姿做仅含机器人的搜索，工具会提示缺少场景碰撞检查。
- 每个组合的 JSON 报告默认保存在 `runs/base_search/<task>/`，含候选数量、淘汰原因、前三个位置和各关键帧的臂关节解。可用 `--output-dir` 指定其他目录。默认更新每个组合对应 YAML 中的任务条目，保留其他任务。任一型号无解时本批不写入布局。

## 配置和复现

安装变换由 `configs/robots/<hand>.yaml` 的 `left/right.arm_mounts.<arm>` 提供。复用运行时 MJCF 装配流程，法兰到手根、手根到腕的偏移都会计入求解。型号、默认臂姿和偏航角继续由 `configs/arms/<arm>.yaml` 管理。搜索结果只存两点，间距由坐标推导。

```yaml
# configs/dual/ur5e_wuji2.yaml
water_filling:
  left: [-0.31, -0.68, -0.1]
  right: [0.31, -0.68, -0.1]
```

`load_dual_base("ur5e_wuji2", "water_filling")` 返回校验后的坐标，未配置时返回 None。数据集构建器在选定机器人后调用任务的 `configure_bimanual`，将布局保存为 `SceneSpec.dual_base`。未配置的厨房任务使用该型号默认间距和 Y、厨房默认安装高度。已有数据集需重新 prepare 才会采用新布局。关节动作协议在有布局时提供 `action_schema["dual_base"]`。搜索结果中的关键帧只用于验证，任务仍然单独定义初始姿态。切换为七轴机械臂时接水任务使用该型号的默认关节初值。

## 方法和局限

1. 在给定的 D、Y、Z 网格上搜索，排除底座重叠和厨房立柱超出安装范围的情况。在前三名周围各轴加减 2 cm 细化，范围不超过原网格边界。
2. 按关键帧顺序做带关节限位的阻尼最小二乘 IK。先用标定姿态，必要时尝试固定随机种子的其他起点。每帧的位置和角度误差阈值为 0.1 mm 和 0.001 rad。
3. 检查运动臂连杆与桌面、物体、双手和机械臂的穿透，允许手指接触物体。场景物体保持在初始位姿，立柱用安装范围约束处理。评分取两臂和各帧的最差指标，权重为归一化雅可比矩阵最小奇异值 0.65、关节余量 0.20、肘部前伸 0.15。平移分量按 0.30 m 缩放，前伸 0.15 m 时该项得满分。
4. 离散关键帧可达不保证连续轨迹或接触操作成功。安装后仍需用 Motrix 验证实际策略。接水示例中的取杯参考点比原始 UR5e 脚本高 12 mm，以避开 KUKA 腕部与桌面的干涉。

运行 `.venv/bin/python -m pytest -q tests/test_arm_base_search.py` 可验证三种机械臂的布局、JSON 回放和 Motrix 手腕位姿。
