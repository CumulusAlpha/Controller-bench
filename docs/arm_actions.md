# Track 4–6 的机械臂和手联合控制

在任务插件的 `SceneSpec` 里选择 `robot_id="ur5e_wuji"`。默认的 `wuji_hand_v2` 仍然是固定手掌。两个配置共用 `TaskRuntime`，无需切换任务管理器。

```python
from controller_bench.core import SceneSpec

scene = SceneSpec(robot_id="ur5e_wuji", hand_mode="single_right")
```

## 模型和坐标系

- `configs/robots/ur5e_wuji.yaml` 对应单台 UR5e 与 Wuji 右手。依赖外部的 DexBioLab MJCF、被挂载的手模型及相对路径引用的网格。配置文件列出了候选路径。缺失模型会明确报错。
- `base_body` 指机械臂底座，`eef_body` 指挂载的手掌。场景合成时在内存中展开手模型，保留安装变换与关节前缀，保证 UniSim 和 Motrix 看到相同的关节列表。
- 默认保留 MJCF 的底座位姿。用 `initial_robot_base_pose` 覆盖底座的世界位姿。臂手场景的手掌位姿由关节正运动学决定，固定手场景沿用 `initial_hand_pose`。
- 配置内的 `default_qpos` 按 `arm_joint_names`、`hand_joint_names` 顺序拼接。外部传入的 `initial_robot_qpos` 和整机动作使用实际执行器顺序。请勿沿用固定手的 20 维初值，可省略以采用配置默认值。
- 所有位置使用米，旋转关节使用弧度。`Pose6D` 四元数使用 WXYZ。EEF 动作中的 rot6d 按 Wuji Bench 的[列顺序](https://github.com/JasonZhw/wuji-bench/blob/c8a5d9ca7dd592cca285091ada8f1bb9d070744c/src/wuji_bench/utils/rotation.py)排列，即旋转矩阵第一列后接第二列。

## 动作

在 Python 控制器或 Unix Socket worker 中返回 `ActionCmd`。以下维数针对当前 UR5e 与 Wuji 右手的配置。

| mode | joint_targets | 语义 |
| --- | --- | --- |
| `absolute_qpos` 或 `joint_position` | 26 | 所有执行器的关节目标 |
| `delta_qpos` 或 `joint_delta` | 26 | 相对当前实测关节位置的增量 |
| `absolute_eef_pose` | 29 | 世界坐标 xyz、rot6d、20 个手指关节位置 |
| `delta_eef_pose` | 29 | xyz 增量、rot6d 增量、20 个手指关节增量 |

增量末端命令以最近的末端目标为基准，回合首帧以实测手掌位姿为基准。rot6d 分量相加后正交化。手指增量以实测关节值为基准。连续回合不共享目标和观测历史。

```python
from controller_bench.core import ActionCmd

# 手掌世界 X 方向平移 1 mm，保持朝向，手指增量为零
cmd = ActionCmd(mode="delta_eef_pose", joint_targets=[0.001, 0, 0] + [0.0] * 6 + [0.0] * 20)
```

## 观测和对接

臂手场景在 `controller.reset(episode_meta)` 中提供 `episode_meta["action_schema"]`。其中 `modes[mode]` 给出 `shape`、`names` 与 `units`。手指在 EEF 动作中按 `hand_joint_names` 写入。每回合报告保存实际 `robot_id` 和 `action_modes`。

`obs.proprio` 保留原有的 `robot_qpos`、`robot_qvel`、`hand_pose` 和指尖数据。臂手场景额外提供 `arm_qpos`、`hand_qpos`、`arm_eef_pos` 和 `arm_eef_rot6d`。每项都有 `absolute` 和相对上一帧实测值的 `delta`，第一帧的 `delta` 全零。切换回整机关节模式会清除末端目标历史。

也可在 `ActionCmd` 中单独提供 `wrist_pose_target=Pose6D(...)`。此时 `joint_targets` 仅包含手指关节。使用 `joint_position` 时位姿为绝对值，使用 `joint_delta` 时位置为世界坐标增量，旋转为左乘参考姿态的增量四元数。该封装不能与扁平 EEF 模式叠加。

## 执行和限制

末端模式通过 Motrix CPU 的 `IkChain` 与 `DlsSolver` 求解，以实测关节位置为初始值。求解使用独立的 SceneData，不推进评测环境。UR5e 配置默认开启 `eef_bias_compensation`，在末端模式下为关节伺服目标加上动力学偏置除以位置增益的补偿量。关节模式直接控制，不叠加该补偿。不可达、退化旋转、越界 IK 解和错误维度会报错。

当前验证范围为 Motrix CPU 的单臂单右手仿真。没有加入双臂、实机通信、路径规划或碰撞规避。IK 解只描述末端目标。接触、限位和动态负载仍可能造成跟踪误差。

`tests/test_arm_sim.py` 包含真实模型的物理执行和 Socket 回归。机器没有所需 MJCF 时，依赖资产的测试会跳过。
