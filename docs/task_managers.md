# Track 4–6 的任务管理架构

Track 1–3 保留原有的 `EpisodeSpec → S0Runner` 路径。Track 4–6 由任务插件声明场景、提示和判据，统一交给 `TaskRuntime` 执行。两条路径共用 `BaseTaskEnv`、UniLab 仿真后端、S0 协议和观测过滤器。

本实现参考 [Wuji Bench 的 manager 生命周期](https://github.com/JasonZhw/wuji-bench/blob/c8a5d9ca7dd592cca285091ada8f1bb9d070744c/src/wuji_bench/runtime/motrix_runtime.py) 和 [在线评分接口](https://github.com/JasonZhw/wuji-bench/blob/c8a5d9ca7dd592cca285091ada8f1bb9d070744c/src/wuji_bench/runtime/evaluation.py)。Controller-bench 用已有的 `EpisodeSpec` 保存具体任务定义，每次运行一个环境，每个控制步采样一次。没有新增 Wuji Bench 运行时依赖、任务、资产或控制策略。默认任务表为空。

## 数据和控制流

```text
prepare → TaskDatasetBuilder → BaseTask.build_episode → dataset.json
eval    → TaskEvaluator → TaskRuntime.session → BaseTask.reset / run_reward
                           │
                           ├─ DescManager → Agent → PlanManager → 计划子目标
                           ├─ ObservationManager → S0 → RobotManager → BaseTaskEnv.step
                           │        ↑                                      │
                           │        └──────────── 最新状态 ────────────────┤
                           └─ BaseTask + CapabilityManager ←───────────────┘
                                   ↓ extract_signals
                              EvaluationManager → 逐回合结果 → JSON / Markdown
```

| 模块 | 负责的工作 |
| --- | --- |
| `tasks/base.py` | `@register_task` 注册无参任务类，按轨道发现任务。每个回合创建新实例。 |
| `runtime/base.py` | 管理器按 `configure → initialize → reset` 装配，退出时逆序 `close`。可选能力管理器只随声明它的任务实例化。 |
| `runtime/managers.py` | `SceneManager` 校验场景、重置和关闭环境。提示、计划、观测和动作各有独立管理器。 |
| `runtime/runtime.py` | `TaskRuntime` 统一管理单回合资源、动作执行、信号采样和结束条件。调用者负责关闭可复用的 S0。 |
| `runtime/evaluation.py` | `EvaluationManager` 记录保持时间、失败原因、阶段分、指标和缺失信号。 |
| `runners/task_runner.py` | 构建数据集，批量运行回合，按任务及全局汇总。 |
| `runners/task_cli.py` | 三条轨道共享 CLI。只从显式指定的可信 Python 模块加载代码。 |

## 轨道差异

| Track | Agent 收到的提示 | 默认成功条件 |
| --- | --- | --- |
| 4 | `language_instruction` | 一个原子目标，按数据集目标的位姿容差和连续保持步数判定。 |
| 5 | `language_instruction` | 注册的功能判据连续成立。 |
| 6 | `demo_video_path` 和 `demo_stage_annotations` | 与 Track 5 配对时共用场景、种子、判据及参数。 |

Agent 依照 `BaseAgent` 接收初始状态副本和公开技能列表。提示中剔除 checker、参数和私有元数据。默认 `OracleAgent` 直接读标注计划，适合验证执行链路。视频文件存在性及非空检查由框架完成，视频解码与理解由自定义 Agent 完成。仿真相机、触觉及机器人能力仍以原后端实际支持为准。

Agent 计划仅决定 S0 执行的目标。控制器按 manifest 接收过滤后的观测和格式化目标。中间目标按其几何容差、保持步数及步数上限推进，最后一个命令执行至任务终止或回合预算用完。任务评分始终读取原始 episode 和物理状态。掉落等失败判据优先于成功。无效计划计失败并降低 API 有效率。缺失必要信号的回合记为 `incomplete`，成功和分数为 `null`，分别报告数量并从成功率和均分的分母中排除。

## 接入自己的任务

1. 在独立 Python 模块中用 `@register_task` 装饰 `BaseTask` 的子类，声明唯一的 `task_id`、`tracks` 和 `available_skills`。Track 5/6 可用同一个类，按 seed 创建相同场景和判据，只替换提示。框架不会自动推断两个任意数据集是否配对。
2. 实现 `build_episode(track, *, seed, demo_video_path)` 返回 `EpisodeSpec`。构建器写入 `metadata.task_id` 和 `metadata.seed`。每个 seed 需要唯一的 episode ID。目标用场景中的 `ObjectSpec.name` 关联物体。运行时从 JSON 新建任务实例，判据需要的配置请随 episode 保存。
3. Track 5/6 用 `@register_functional_checker(name)` 注册 `(state, episode) -> bool`，并填写 `prompt.functional_checker_id`。缺少判据会在创建仿真前报错。默认几何目标要求物体位姿，功能任务最后一步也支持手部位姿或关节目标。
4. 扩展 `extract_signals(state, env)` 和 `run_reward(evaluation, episode, control_dt)`。沿用默认判据时调用父类方法，再用 `score` 和 `metric` 添加阶段分与指标。自定义判据时注册一个 `check(predicate, hold_s=...)`，按需注册多个 `fail`。阶段分默认首次通过后保留，`final=True` 仅看最后一次采样。成功记 100 分。
5. 需要额外传感器时在任务的 `capabilities` 元组声明 `CapabilityManager` 子类，指定唯一的 `capability_name`。其 `extract_signals(state)` 只提供额外评测信号，禁止覆盖已有信号。无需修改各 Track 的入口或底层仿真循环。

## 命令行

在仓库根目录执行。正式插件应安装到当前 Python 环境或加入 `PYTHONPATH`，准备和评估时都通过 `--task-module` 指定。可用 `--agent package.module:AgentClass` 加载无参的 `BaseAgent` 子类，用 `--socket` 连接外部 S0。

```bash
.venv/bin/cbench prepare track4 --list-tasks
.venv/bin/cbench prepare track5 --task-module "$TASK_MODULE" --task "$TASK_ID" --seed 7
.venv/bin/cbench prepare track6 --task-module "$TASK_MODULE" --task "$TASK_ID" --seed 7 --demo-video "$DEMO"
.venv/bin/cbench eval track6 --task-module "$TASK_MODULE" --agent "$AGENT_CLASS" --controller hold
```

默认数据集位于 `datasets/processed/<track>/dataset.json`。默认报告位于 `runs/<track>/eval_report.{json,md}`。多次运行可通过 `--output-dir` 分开保存。对照评测需要各自运行并核对配对样本，框架不会自动计算跨报告的差值。

以下冒烟测试只加载 `tests/fixtures/task_plugin.py` 中的本地测试夹具，不需要正式任务包。保持姿态运行两步应当超时。

```bash
out=$(mktemp -d)
PYTHONPATH=tests .venv/bin/cbench prepare track4 --task-module fixtures.task_plugin --task tip_block --output-dir "$out"
PYTHONPATH=tests .venv/bin/cbench eval track4 --task-module fixtures.task_plugin --dataset "$out/dataset.json" --max-steps 2 --output-dir "$out"
```

## 机械臂动作

配置单臂和手的联合控制时，请参阅[动作协议、关节顺序与末端位姿](arm_actions.md)。
