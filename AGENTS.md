# Controller-bench 任务开发指南

本指南适用于 Track 4–6 的任务设计、实现和验证。先确认任务规格和运行环境，再通过任务插件接入。默认在 `motphys:~/Controller-bench` 验证。

## 1. 选择 Track 并写清任务规格

| Track | Agent 输入 | Benchmark 如何判定成功 |
| --- | --- | --- |
| Track 4 · 单臂 | 非空的 `language_instruction` | 单臂场景，每回合一个物体位姿目标。默认检查位姿误差和 `hold_steps`，可自定义接触、稳定性和动作历史判据 |
| Track 5 · 双臂 | 非空的 `language_instruction` | 双臂场景使用 `hand_mode="bimanual"`，已注册的功能判据根据仿真状态检查任务效果，可增加阶段分 |
| Track 6 · Video Conditioned | `demo_video_path` 和可选的 `demo_stage_annotations` | 与 Track 5 使用同一套功能评测接口。做配对评测时复用任务类、seed、场景、目标、判据、参数和预算，只切换公开提示 |

开始写代码前，明确任务对象、初始状态和随机化范围、机器人配置、成功与失败的物理条件、容差、保持步数和回合预算。功能任务要能区分“接近目标”和“完成任务”。例如，物体入槽可以检查边界是否完全进入槽内、是否落在支撑面上，以及线速度和角速度是否低于阈值。确认初始状态未满足成功条件，并用与任务难度相称的正例验证条件可达。

## 2. 对齐现有架构

```text
prepare → TaskDatasetBuilder → BaseTask.build_episode → dataset.json
eval    → TaskEvaluator → TaskRuntime
                          ├── SceneManager → BaseTaskEnv → UniLab / MotrixSim
                          ├── DescManager → Agent → PlanManager
                          ├── ObservationManager → S0 → RobotManager → 仿真一步
                          └── BaseTask + CapabilityManager → EvaluationManager
                              最新物理状态 → 评测信号 → JSON / Markdown 报告
```

- **任务插件**负责声明场景、公开提示、标注计划、评分规则和评测信号。新增任务从插件和任务资产入手。各 Track 的 CLI、`TaskRuntime`、`RobotManager` 和 Track 1–3 的 `S0Runner` 属于共享基础设施。
- **Agent 和 S0**负责决策与执行。评测时必须显式指定 Agent。ToolAgent 接收过滤后的提示、工具描述和公开上下文，按需请求观测。自定义规划器接收过滤后的提示、初始状态副本和公开技能列表。S0 根据自己的 manifest 接收观测与当前子目标。Benchmark 从原始 `EpisodeSpec` 和每步实际仿真状态计算成绩。将 checker、阈值、私有元数据和评测目标留在评测侧。
- **运行时**负责仿真推进和资源释放。任务在 `reset(seed=...)` 中初始化自己的回合状态。额外信号可通过任务声明的 `CapabilityManager` 提供，由运行时按回合装配，退出时逆序清理。

## 3. 实现任务插件

单臂任务放在 [Track 4](tracks/track4_language_atomic/tasks/)，双臂任务放在 [Track 5](tracks/track5_functional/tasks/)。每个任务独立建包 `<task_id>/`，其中 `task.py` 定义场景和判据，`policy.py` 存放脚本策略，`README.md` 说明初态、评分和验证范围。`__init__.py` 导入任务类，使 `--task-module tracks.<赛道目录>.tasks.<task_id>` 能直接注册任务。共用道具和控制函数放在该赛道目录，`src/controller_bench/tasks/` 保留框架接口、注册和采样逻辑。Track 6 复用语言任务的实现。

1. 将任务写成可导入的 Python 模块，用 `from controller_bench.tasks import BaseTask, register_task` 接入。用 `@register_task` 注册无参类，声明唯一的 `task_id`、非空的 `available_skills` 和支持的 `tracks`。Track 枚举分别为 `TrackId.TRACK4_LANGUAGE_ATOMIC`、`TrackId.TRACK5_FUNCTIONAL`、`TrackId.TRACK6_VIDEO_CONDITIONED`。使用 `--task-module` 显式加载模块，测试夹具放在 `tests/fixtures/`。
2. 实现 `build_episode(self, track, *, seed=0, demo_video_path=None) -> EpisodeSpec`。用局部随机数生成器（例如 `Random(seed)`）采样，返回与请求一致的 track、可复现且唯一的 `episode_id`、来源、`SceneSpec`、`GoalSpec` 列表、`PromptContext` 和回合步数上限。构建器写入 `metadata.task_id` 和 `metadata.seed`。把回放和评分需要的配置存进 episode，`eval` 从 JSON 读取 episode 并新建任务实例。
3. 用 `SceneSpec.objects` 定义任务物体、用 `SceneSpec.background` 定义背景和道具。物体的 `ObjectSpec.name` 要唯一，`GoalSpec.target_object_id` 和 `FullSimState.object_poses` 的键都用这个名字。长度用米，角度用弧度，`Pose6D` 四元数用 WXYZ，MJCF 盒子尺寸用半边长。验证模型和网格路径能在运行机器上解析。需要关节化道具或传感器时，先在实际后端确认场景加载和信号绑定。
4. 填写评测侧的 `GoalSpec`。每个 goal 的 `skill` 都要在 `available_skills` 中，且所选 S0 能执行对应目标。几何目标和中间子目标提供 `target_object_pose`、容差、`hold_steps` 和 `max_steps`。Track 5/6 的最后一步可以使用手掌位姿或整机关节目标，仍需关联场景中的任务物体。自定义规划器提交的计划中，中间目标超时会结束执行，最后一步持续到任务终止或回合预算用完。
5. Track 4 使用自定义物理判据时，在任务类声明 `functional_checker_id`，并将同名判据写入 episode。Track 5/6 必须有功能判据。用 `from controller_bench.core.registry import register_functional_checker` 导入注册器，通过 `@register_functional_checker("唯一名称")` 注册 `(state: FullSimState, episode: EpisodeSpec) -> bool`。在 `prompt.functional_checker_id` 绑定名称，在 `prompt.functional_checker_params` 保存阈值和几何参数。配对任务用同一个场景构建函数，先按 seed 构建场景和判据，再按 Track 构建提示。Track 6 的视频路径需要在评测机上指向非空的实际文件。视频解码和理解由传给 `--agent` 的视频 Agent 完成，阶段标注只提供可公开的信息。

可直接查看测试模块中的 [`TipBlockTask` 和 `SeatBlockTask`](tests/fixtures/task_plugin.py)。前者展示 Track 4 的单目标定义，后者展示 Track 5/6 的配对构建、功能判据和阶段分。

## 脚本目录约定

- `scripts/` 只放稳定、受支持的命令行入口，例如评测、训练、数据准备，以及可复用的可视化工具。
- `draft_scripts/` 放测试性、探索性和一次性开发脚本，不作为正式 benchmark 入口。

## 每项任务都要提供脚本策略

新增任务时，同时交付对应的 `ScriptPolicy`、可直接运行的 `draft_scripts/run_<task>_demo.py` 和成功判据测试。参考 Wuji Bench 的 `thirdparty/wuji-bench/scripts/run_d01_1_demo.py`。同一物理任务的语言和视频版本可复用策略。策略遵守 S0 的 reset、观测和动作协议，通过真实控制命令完成任务，不可改写状态、施加额外外力或读取私有判据。演示要能指定 seed、输出目录并保存评测结果。用同一套判据在 Motrix 上验证脚本正例和静置反例，记录可达范围及局限。入口示例见 `draft_scripts/run_hammer_nail_demo.py`。

## 4. 定义评分和观测

- `extract_signals(state, env)` 从最新物理状态生成布尔值或有限数值。先检查物体、速度或接触信号是否可用。必要观测缺失时，省略对应信号，让成功或失败谓词直接索引该键。评测器可据此把缺测回合标记为 `incomplete`。用零、默认位姿或 `False` 填补缺测会影响评分。
- 默认 `BaseTask.run_reward(evaluation, episode, control_dt)` 注册成功判据、掉落失败和可用的几何指标。保留默认判据时先调用 `super().run_reward(...)`，再扩展 `fail`、`score` 和 `metric`。需要替换终局判据时自行注册恰好一个 `evaluation.check(...)`。每步评测一次，失败优先于成功。`N` 个连续控制步对应 `hold_s=(N - 1) * control_dt`，首个有效样本已计一步。
- `evaluation.score(name, predicate, points)` 在阶段首次达成时记分，`final=True` 只按最后一次采样计分。`evaluation.metric(name, signal, peak=True)` 记录峰值，默认记录最新值。成功为 100 分。普通超时可保留阶段分，缺测回合的成功和分数为 `null`。
- 新增能力时在 `BaseTask.capabilities` 声明 `CapabilityManager` 类，使用唯一 `capability_name`。能力生成的评测信号键必须与任务和其他能力的键互异。向控制器提供观测需要通过已有 manifest 和观测链路。

## 5. 选择机器人配置

| 任务需求 | 配置和控制方式 |
| --- | --- |
| Wuji Hand 2.2 右手 | `SceneSpec(robot_id="wuji2", hand_mode="single_right")`，20 个手指关节 |
| UR5e + Wuji Hand 2.2 右手 | `SceneSpec(robot_id="ur5e_wuji2", hand_mode="single_right")`。UR5e 与 Wuji2 资源分开存放，运行时装配。用 `WUJI2_MODEL_DIR` 指向 hand2_2，核对模型名 `wujihand2_2-right` 和实际关节名称，参阅 [锤钉任务](tracks/track4_language_atomic/tasks/hammer_nail/README.md) |

使用 UR5e 时，可省略 `initial_robot_qpos` 采用配置默认值。显式设置时使用全部 26 个执行器的实际顺序。用 `initial_robot_base_pose` 调整底座，手掌位置由关节构型决定。S0 从 `episode_meta["action_schema"]` 读取动作名称、维度和顺序。关节模式为 26 维，末端模式为 29 维（世界坐标 XYZ + Rot6D + 20 个手指关节），末端动作在仿真执行侧转换为臂关节目标。Floating Wrist 和 Franka 目前属于扩展方向。详见[臂手动作协议](docs/arm_actions.md)。

## 6. 准备数据集并验证

在仓库根目录运行。用 `uv pip install --no-deps -e .` 更新已有可编辑安装，或将仓库根目录和 `src/` 放进 `PYTHONPATH`。验证语言任务和视频任务配对时使用相同的任务和 seed，输出到不同目录。

```bash
export PYTHONPATH="$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
TASK_MODULE=fixtures.task_plugin
TASK_ID=tip_block
TRACK=track4
out=$(mktemp -d)
video_args=()
if [ "$TRACK" = track6 ]; then
  video_args=(--demo-video "$DEMO_VIDEO")
fi

.venv/bin/cbench prepare "$TRACK" --list-tasks --task-module "$TASK_MODULE"
.venv/bin/cbench prepare "$TRACK" --task-module "$TASK_MODULE" \
  --task "$TASK_ID" --seed 7 --output-dir "$out" "${video_args[@]}"
.venv/bin/cbench eval "$TRACK" --task-module "$TASK_MODULE" \
  --dataset "$out/dataset.json" --agent fixtures.tool_agent:WaitProbe --tool-mode s0 \
  --backend motrix --max-steps 2 --max-turns 1 --max-tool-steps 2 --output-dir "$out"
```

该冒烟示例用两步静置验证任务注册、数据回放、场景加载、工具调用和评分链路。`WaitProbe` 读取公开的机器人状态并调用 `wait`，无需模型服务。预期 `api_valid: true` 和 `failure_reason: timeout`。检查报告里的 `robot_id`、`action_modes`、`missing_signals`。对 Track 5/6 的测试夹具可改用 `TASK_ID=seat_block`，将 `TRACK` 设置为 `track5` 或 `track6`。Track 6 还需将 `DEMO_VIDEO` 设置为评测机上的非空视频路径。

实际评测须显式传入 `--agent module:AgentClass`。可用 `--tool-mode s0 --socket "$SOCKET_PATH"` 连接外部 S0。Track 6 验证视频策略时传入能处理视频的 Agent。

交付前按任务实际能力验证以下内容，并在结果中记录任务 ID、track、seed、后端、控制器及报告路径。

- 同 seed 场景和判据可重现，数据集能从 JSON 回放。配对的语言和视频样本除 track、episode ID 和提示外，场景、目标、checker 参数和预算一致。
- 初始状态不成功。正例能满足判据和保持要求，越界、掉落、未稳定或超时等适用反例能区分。必要信号缺失时报告 `missing_observation`。物理可达性和视频 Agent 结果只记录已跑过的验证。
- 至少运行相应的任务测试和一次 Motrix 冒烟检查。现有共享回归入口为 `python -m pytest tests/test_task_plugin.py tests/test_task_runtime.py tests/test_evaluation_manager.py`。涉及臂手动作时加跑 `tests/test_arm_manager.py` 和 `tests/test_arm_sim.py`。

实现细节可查阅[任务管理器实现](src/controller_bench/runtime/managers.py)、[数据类型](src/controller_bench/core/types.py)和[评分实现](src/controller_bench/runtime/evaluation.py)。


<!-- cbench-from-image -->
## 图片任务开发

在这个项目里，用户只发送灵巧操作任务图、初末态示意或带箭头的任务题卡时，默认请求实现该任务。使用 $cbench-from-image，若技能列表未显示它，直接读取 `.agents/skills/cbench-from-image/SKILL.md`。在当前机器的当前项目开发，不自动 SSH。先判断是新增任务还是修改现有任务。只向用户确认尚未确定的 eval 判据，其余细节按项目惯例处理。CheckSuccess 默认由物体自行运动，区分引导演示和真实判分。用户有明确要求时以用户为准，普通图片问答和无关截图不启动开发。
<!-- /cbench-from-image -->
