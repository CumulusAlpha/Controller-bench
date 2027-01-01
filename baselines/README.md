# 接入外部 S0 控制器

## 已有接口与运行示例

评测进程持有仿真器、任务、评分和数据过滤逻辑。算法进程可以使用自己的 Python、模型库和 checkpoint。通信层只需标准库与 [cbench_worker](../src/cbench_worker/)，不需要安装 Controller-bench。下面的示例使用 Unix 域套接字，同一 Worker 依次处理各个连接。

在仓库根目录打开两个终端。第一个启动[示例策略](socket_worker_example.py)。这里用 `-S` 验证通信代码无需 site-packages，实际加载模型时请去掉 `-S`。

```bash
PYTHONPATH=src python -S baselines/socket_worker_example.py --socket /tmp/s0.sock --mode hold
```

第二个使用 Bench 环境和已经准备好的 Track 1 数据。示例默认声明 `wuji2`，请选择首条回合为 Wuji 单手的数据。当前 Track 1 构建器可能混入双手回合，双臂模式需要带臂的机器人。

```bash
.venv/bin/cbench eval track1 --socket /tmp/s0.sock --max-episodes 1
```

独立部署时，复制整个 `src/cbench_worker/` 到算法项目的 Python 搜索路径下，或把本仓库的 `src` 加到 `PYTHONPATH`。两端需要访问同一套接字路径。路径已占用时启动会失败，正常退出会清理本进程创建的套接字。原有类型化的 `controller_bench.adapters.S0SocketServer` 仍可用于安装了 Bench 的环境。

从示例复制 `ExamplePolicy`，替换观测、推理和动作代码。Worker 不需要继承任何基类。

| 时机 | 策略提供的接口 | 责任 |
| --- | --- | --- |
| 连接时 | `manifest` 字典 | 声明名称、版本、目标类型、观测模态、泛化范围、机器人 ID、期望控制周期（秒） |
| 每回合 | `reset(episode_meta)` | 核对机器人，建立关节映射，清空 RNN、历史、滤波器、上次指令和四元数符号缓存 |
| 每个决策时刻 | `act(obs) -> dict` | 编码公开观测、运行原策略、解码为 Bench 支持的动作。数组转为有限数值组成的 JSON 列表 |

协议为 `controller-bench-s0-v1`，消息使用四字节大端长度和 UTF-8 JSON。先握手，再 reset，再 act。策略报错后重新连接并 reset。Bench 端按 [ControllerManifest](../src/controller_bench/core/taxonomy.py)、[ObsPacket 和 ActionCmd](../src/controller_bench/core/types.py) 处理数据。当前榜单分组依据为观测模态、目标类型和泛化范围。调度器按声明的控制周期调用策略。任务准备阶段选择机器人，算法在 reset 时检查是否兼容。

## 每个 baseline 的建议结构

```text
baselines/<name>/
  worker.py          # manifest、加载 checkpoint、reset、act、启动 Socket
  observation.py     # 关节重排、坐标变换、历史、归一化、组装张量
  action.py          # 模型输出解码、积分、平滑、限幅、重排
  calibration.yaml   # 可选，策略坐标、参考点、特征顺序和训练参数
  tests/             # 固定输入的观测、动作与重置回放
```

小型策略可以像示例一样只写一个文件。先把第三方项目的依赖留在算法环境中。多个策略确实共享的功能再提取为工具函数。物理装配沿用 [arms 和 hands 配置](../docs/arm_actions.md)。默认初态和允许的随机化范围由任务定义。Wrapper 只解释数据和产生动作，不能移动桌面、恢复训练初态或更改评分条件。

### 观测与动作边界

- 现有每步输入有 `step_index`、`sim_time_s`、`active_goal_index`、`proprio`、`goal` 和按模态开放的字段。[过滤器](../src/controller_bench/adapters/obs_filter.py)提供关节位置和速度、手及指尖位姿。`state` 还可以读取物体位姿和速度。当前目标按 [goal_type](../src/controller_bench/adapters/goal_formatter.py) 投影。不能向算法转发完整仿真状态、隐藏目标、事件或评分判据。
- 六个 Track 共用 [ControlScheduler](../src/controller_bench/runtime/control.py)。每次 reset 提供 `hand_mode`、`physics_dt`、`evaluation_dt`、`control_dt`、`action_schema` 和 `observation_schema`。动作按 `action_schema.modes.absolute_qpos.names` 排列，`joint_position` 表示每个执行器一个绝对目标。增量和 IK 命令在新决策时转换一次。
- `observation_schema` v1 提供关节名、关节位置单位、世界坐标约定、手根和指尖名称、观测与目标类型。实际仿真环境也提供重置时的基座位姿。仅 `state` 提供 `object_geometry`，其中为物体类别、MJCF 形状、尺寸及碰撞部件的局部变换。盒子的尺寸是半边长。
- 策略可在 `manifest.metadata.robot_frames` 列出需要的机器人刚体名。Bench 按实际装配的机器人子树校验，拒绝场景物体与重复名称。每个决策时刻从 `obs.proprio.robot_frames` 读取这些刚体的世界位姿。其余观测继续由模态过滤器控制。
- 目标改变时检查目标 ID、物体 ID 和位姿，支持同一索引上的重规划。只刷新与目标有关的缓存，保留连续控制所需的上一动作。整个回合重置时清空全部历史。

### SimToolReal 适配

参阅[完整运行命令与测试](simtoolreal/README.md)、[观测编码](simtoolreal/observation.py)和[模型推理与解码](simtoolreal/worker.py)。

1. 使用 `kuka_iiwa_14_sharpa`、`single_left`、`state` 和 `object_centric`。该模型需要操作物体的目标位姿。按名称将 Bench 关节重排为策略的 7 臂加 22 手关节。逆映射用于输出。关节限位归一化按训练值，执行时再检查 Bench 的物理限制。
2. 记 `T_A_B` 为把 B 坐标变到 A 的刚体变换。以机器人基座 R 对齐 Bench 世界 B 和策略世界 P，计算 `T_P_B = T_P_R @ inverse(T_B_R)`。若对象原点和策略参考点不同，当前位姿和目标位姿均按 `T_P_ref = T_P_B @ T_B_object @ T_object_ref` 转换。同一点的线速度和角速度只旋转，换参考点时线速度还需加入角速度引起的分量。位姿单位为米，Bench 四元数 WXYZ，模型原始四元数字段为 XYZW，跨帧选择与上帧同半球的符号。
3. 原策略掌心来自 link7 局部偏移 `[0, -0.02, 0.16]`，指尖来自五个 DP 末节的局部偏移 `[0.02, 0.002, 0]`，顺序为食指、中指、无名指、拇指、小指。策略通过 robot_frames 直接申请这些坐标系。物体参考点和尺寸来自获准公开的几何数据。不得直接用网格原点代替策略参考点。
4. 拼接 140 维特征，包括归一化关节角、速度、上一目标、掌心位姿、物体朝向、相对指尖、关键点与目标误差、尺寸特征。模型输出的 29 维值中，臂按训练周期积分，手映射到绝对角度。按原策略限幅、平滑后返回 `joint_position`。复现原实现的初始目标和第一步时序。
5. 以固定姿态验证 FK 和坐标往返。随后用原项目录制的同一帧及相同历史逐项比对观测和解码动作，再跑多帧、目标切换、重置和闭环。基座相对桌面的高度、初始手型、摩擦和驱动器增益差异要单独记录。刚体变换无法消除这些差异。若建立训练初态诊断场景，单独报告结果。

### 高层目标与调度

Track 1–3 使用现成的活动目标来隔离低层执行能力。Track 4–6 的 `BaseAgent.plan_goals` 可把语言或视频解析成物体、参照物及相对变换，几何模块根据公开观测转换为合法的世界系 `GoalSpec`。Track 4 的常规计划每次只有一个目标，多阶段可在允许反馈的模式下使用 `ToolAgent` 的 `control_s0`。评测目标始终由任务持有。双臂任务还需要明确双臂分工。

[PoseAgent](pose_agent.py) 用本地 GGUF 模型将一次语言指令转为受限的物体操作，再计算世界位姿。它支持原地扶正、倒置、保持朝向、上移 5 或 10 cm，适用于局部 +Z 朝上的物体。它假设原地翻转前后物体中心高度相同。其他技能、视频和双臂协调需要另配 Agent。

默认物理频率为 500 Hz，任务每 10 个物理步评分一次。所有评测入口支持 `--physics-hz`，要求每个评分周期包含整数个物理步。调度器按策略的 `manifest.control_dt` 决定推理时刻。以 600 Hz 物理仿真为例，20、50、60 Hz 的策略分别每 30、12、10 个物理步调用一次。非整数周期按绝对时间取最近的物理步，误差至多半个物理步。控制周期短于一个物理步时拒绝运行。

任务仍使用原采样网格。默认每个 `max_steps`、`hold_steps`、`trigger_step`、反馈窗口及工具步数中的一步代表 20 ms。连续 N 个样本的时间跨度为 (N−1) × 20 ms。策略收到的 `step_index` 是从 0 开始的决策编号，`sim_time_s` 来自累计物理步数。ToolAgent 的 wait 暂停策略时钟。Track 1–3 的平滑度按评分网格采样的绝对目标计算。每回合的 `timing`（Track 1–3 在 `metadata` 内）记录物理与评分频率、请求频率、按首末次调用间隔计算的频率、最大时间偏差、调用数和耗时。短于两次调用时实测频率为空。跨策略对比请保持物理频率、评分网格、场景和预算相同。
