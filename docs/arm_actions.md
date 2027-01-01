# 跨机械臂的手腕对齐与控制

在仓库根目录为同一任务生成不同臂手组合。省略 `--hand` 时沿用任务的手。
省略 `--hand-xy` 时采用手配置中的默认手腕位置。示例中的坐标单位是米。

```bash
for arm in ur5e kuka_iiwa_14 flexiv_rizon4; do
  .venv/bin/cbench prepare track4 \
    --task-module tracks.track4_language_atomic.tasks.mug_flipping --task mug_flipping --seed 7 \
    --arm "$arm" --hand wuji2 --hand-xy -0.137 0.521 --output-dir "runs/mug/$arm"
done
```

选择臂、手或手腕坐标时，构建器使用该组合的默认关节角并自动放置底座。
生成的 episode 保存组合 ID 和目标 XY，评测时按同一版本的 YAML 加载。任务的
物体、目标、预算及判据保持不变。此选项用于已配置臂手的笛卡尔目标任务。
没有传入这些参数时，沿用任务自身的初始化配置。

## 配置分工

| 文件 | 字段与坐标系 |
| --- | --- |
| `configs/arms/<arm>.yaml` | 机械臂 MJCF、基座、绕世界 Z 轴的偏航角、底座包围半径、末节、臂关节顺序及默认角度（弧度） |
| `configs/hands/wuji2.yaml`、`configs/hands/sharpa.yaml` | `left_mjcf`、`right_mjcf` 指向各侧模型。`left` 和 `right` 分别定义手根、手腕、关节、指尖与安装变换，两侧共享默认手型，左侧默认手腕目标取 `home_xy` 的 X 镜像 |

每只手在自己的 YAML 里按机械臂 ID 记录安装变换。以 `kuka_iiwa_14_wuji2` 为例，
加载器读取 `configs/arms/kuka_iiwa_14.yaml` 中的 `flange_body`，再取
`configs/hands/wuji2.yaml` 中的 `right.arm_mounts.kuka_iiwa_14`。
`pos` 是手根 `r_mount` 在末节局部坐标系中的位置（米），`quat_wxyz` 是手根在该坐标系中的单位四元数。
新增组合只需在手配置的 `arm_mounts` 下加入对应的机械臂条目。组合 ID 仍为 `<arm>_<hand>`，
无需为组合单独创建 YAML。单独使用 `wuji2` 时不会应用安装变换。

对齐点为 `wuji2:r_wrist`。装配器以默认臂关节角计算从底座到手腕的正运动学，
包含末节到手根的安装变换和手根到手腕的固定变换。将位移按底座偏航角旋转到世界系后得到
`d`，底座位置取 `(x - d.x, y - d.y, table_height)`。手腕高度自然为
`table_height + d.z`。默认关节角和安装旋转共同保证掌面朝下。修改 XY 只平移底座。
底座包围半径向上取整到毫米，桌面边界不足时装配报错。

任务也可以直接设置 `SceneSpec(robot_id="kuka_iiwa_14_wuji2", arm_home_xy=(-0.137, 0.521))`。
显式 `initial_robot_base_pose` 会跳过自动放置，不能同时指定 `arm_home_xy`。
显式 `initial_robot_qpos` 仅改变实际关节初值，底座仍按默认关节角标定。
希望从对齐点开始时应省略这两个显式初值。

| 组合 | 手根在末节的位置（米） | 关节动作维度 |
| --- | --- | --- |
| `ur5e_wuji2` | `wrist_3_link` 的 +Y 方向 0.100 | 26 |
| `kuka_iiwa_14_wuji2` | `link7` 的 +Z 方向 0.045，取自 attachment_site | 27 |
| `kuka_iiwa_14_sharpa` | `link7` 的 +Z 方向 0.095，左手绕 Z 轴 −75°，右手 +75° | 29 |
| `flexiv_rizon4_wuji2` | `link7` 的 +Z 方向 0.081，取自模型端面 | 27 |

KUKA + Sharpa 左手安装变换取自 SimToolReal 的 `iiwa14_left_sharpa_adjusted_restricted.urdf`，右手采用镜像安装。旧数据若依赖原来的 45 mm 安装距离，需要重新生成并验证初态。

新增机械臂时，在臂 MJCF 中使用显式局部铰链轴和 WXYZ 旋转，底座原点在安装面。
校准该臂的默认关节角及对应安装旋转后，运行 `tests/test_arm_alignment.py` 的同类检查。
Flexiv 的安装面来自仿真网格，真实适配器厚度需另行标定。

## 选择左右手和双臂

独立手和单臂按 `SceneSpec.hand_mode` 选择 `single_left` 或 `single_right`。
例如 `SceneSpec(robot_id="ur5e_sharpa", hand_mode="single_left")` 使用 UR5e 和 Sharpa 左手。
直接读取配置时可用 `load_robot_config("wuji2", side="left")`，省略侧别默认取右手。
Wuji Hand 2.2 的左右手来自 wuji-description 的 hand2_2，挂载时可通过
`WUJI2_MODEL_DIR` 覆盖模型目录。Sharpa Wave 来自 h2r-bench 的 set1-v0.5，
移除了浮动腕座，各臂的安装变换按仿真模型的局部轴设置。

同一组合 ID 可以用于三种模式，例如 `SceneSpec(robot_id="ur5e_sharpa", hand_mode="bimanual")`。
直接读取时用 `load_robot_config("ur5e_sharpa", hand_mode="bimanual")`。旧数据中的 `dual_` 前缀仍可读取。

[按手腕位姿搜索双臂底座](search_arm_base.md) 可为不同任务分别保存布局。配置了 `SceneSpec.dual_base` 的场景使用已保存的两侧世界坐标，不能同时设置 `initial_robot_base_pose`。下面说明默认安装方式。

每个型号的 `configs/arms/<arm>.yaml` 包含 `single_right`、`single_left`、`bimanual`。
每侧用 `base_yaw_rad` 和 `default_qpos` 设置底座偏航和关节角。
UR5e 双臂通过 YAML 锚点复用左右单臂姿态，底座相距 0.82 m。
KUKA 和 Flexiv 在 `bimanual.left`、`bimanual.right` 中分别设置双臂初始姿态，底座相距 0.94 m。
两侧肩肘连线近似竖直，前臂的 J5 轴沿安装坐标系 +Y 延伸。Flexiv 的腕部外壳有机械偏置。
三种配置均以两腕和对应指尖关于安装坐标系 YZ 平面对称为准。

`initial_robot_base_pose` 给出双臂安装坐标系。底座位于 `(±base_spacing_m/2, base_y_m, 0)`，左负右正。
显式 `initial_robot_qpos` 覆盖完整初值。关节动作依次为左臂、左手、右臂、右手。

独立手 `wuji2` 和 `sharpa` 分别为 20 维和 22 维。下表为组装后的关节动作维度。

| 机械臂 ID | Wuji 单臂 | Wuji 双臂 | Sharpa 单臂 | Sharpa 双臂 |
| --- | ---: | ---: | ---: | ---: |
| `ur5e` | 26 | 52 | 28 | 56 |
| `kuka_iiwa_14` | 27 | 54 | 29 | 58 |
| `flexiv_rizon4` | 27 | 54 | 29 | 58 |

双臂支持关节控制。在双臂任务的 `prepare` 命令中可用 `--arm flexiv_rizon4 --hand sharpa` 选择组合。
底座布局由双臂配置管理。`--hand-xy` 用于单臂任务。

## 默认工作台与水平前臂

共享四腿工作台的台面为 1.4 m × 1.6 m，中心 XY 为 (0, 0.38) m。
采用默认 Wuji2 手腕 XY、桌高为零时，标定结果如下。

| 机械臂 | 底座 XY（米） | 手腕 Z（米） |
| --- | --- | --- |
| UR5e | (0, 0) | 0.4880 |
| KUKA iiwa 14 | (-0.1340, -0.2163) | 0.7382 |
| Flexiv Rizon 4 | (-0.2540, -0.2122) | 0.6083 |

KUKA 的 J2 − J4 和 Flexiv 的 J4 − J2 均为 π/2。两者的前臂轴线与桌面平行。
Flexiv 的 J5 和 J7 分别为 +π/2 和 −π/2，绕前臂旋转腕部并保持掌面向下。
这使 J6 轴心比末节原点高 73 mm，保留原有连接尺寸，无额外延长件。
`tests/test_arm_alignment.py` 检查三个组合的实际初始姿态、桌面移动、末端控制、
杯位边界的逆解，以及 Flexiv 向杯旁下探时的腕部朝向。

## 控制接口

S0 从 `episode_meta["action_schema"]` 读取当前组合的动作顺序和维度。
三套组合的 `absolute_eef_pose` 都是 29 维，依次为世界系 XYZ、旋转矩阵的前两列
（逐列连接）及手指关节目标。掌面向下的 Rot6D 为 `[-1, 0, 0, 0, 0, -1]`。
`delta_eef_pose` 在上次末端目标或当前姿态上累加后重新正交化。
`absolute_qpos` 和 `delta_qpos` 按各组合的实际执行器顺序发送。
不同臂的限位、碰撞几何和动态响应各异，应分别验证操作轨迹和接触结果。
