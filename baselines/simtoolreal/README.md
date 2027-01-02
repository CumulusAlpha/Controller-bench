# SimToolReal 与本地语言规划器

## 同步源码

主仓库通过 Git submodule 固定 [SimToolReal fork](https://github.com/CumulusAlpha/simtoolreal) 的提交。新机器运行以下命令。

```bash
git clone --recurse-submodules https://github.com/CumulusAlpha/Controller-bench.git
cd Controller-bench
git config --local submodule.recurse true
```

已有普通克隆先运行 `git pull`、`git submodule update --init --recursive` 和 `git config --local submodule.recurse true`。若该路径已有独立仓库，先移到其他目录，保留本地修改、环境和权重。配置完成后日常执行 `git pull` 即可同步主仓库指定的版本。也可以每次显式运行 `git pull --recurse-submodules`。

修改 SimToolReal 前在子模块内切换到开发分支。先推送子模块提交，再在主仓库执行 `git add thirdparty/simtoolreal`，提交并推送版本指针。两边的提交都推送后，其他机器就能同步。

虚拟环境和权重需在每台机器单独准备。使用 Python 3.11 的 SimToolReal 推理环境，权重可通过子模块的 `download_pretrained_policy.py` 下载。回放测试额外使用 `pytest`、`yourdfpy`、`motrixsim-core==1.0.0` 和 `mujoco==4.2.0`。MuJoCo 用于转换 URDF，Motrix 负责仿真。

当前兼容实现依据上游 Sharpa 部署代码和预训练配置重建。测试覆盖观测与动作数值对照、蓝刷六步回放。原开发提交 `92485476` 的完整仿真行为尚未比对。

在 Controller-bench 根目录执行。两个项目的虚拟环境分开。默认使用 thirdparty/simtoolreal 工作区、其中的 `simtoolreal_shared/policy.py`、受限 URDF、`deployment/rl_player.py`、本地 `rl_games` 和 `pretrained_policy/{config.yaml,model.pth}`。Worker 用 PyTorch、SciPy、PyYAML 和原推理依赖，不导入 UniLab、Motrix、MuJoCo 或 Controller-bench 主包。

## 1. 启动 Worker

```bash
export STR="$(realpath thirdparty/simtoolreal)"
mkdir -p runs/str
export PYTHONPATH="$PWD:$PWD/src:$STR:$STR/rl_games"
"$STR/.venv_motrix/bin/python" -m baselines.simtoolreal.worker \
  --socket "$PWD/runs/str/policy.sock" --device cpu
```

可通过 `--policy-dir` 指定模型目录，通过 `--calibration` 指定校准文件。仅支持 KUKA iiwa14 + 左 Sharpa，模型使用 state 模态和物体目标。第一拍以实测关节角初始化上一目标，执行一次归一化零动作。后续调用冻结的确定性网络。该策略的 60 Hz 决策包含第一拍，推理次数比决策数少一次。

默认[校准文件](calibration.yaml)支持杯身与 50 ml 离心管。其参考系通过物体局部绕 Y 轴 −90° 变换，让长轴沿策略 X 轴。普通盒子使用物体中心与全边长，其他物体须提供合适的抓取参考系和全尺寸。找不到标定时会报错。策略使用训练 URDF 做归一化，Bench 在执行时应用自身的限制和增益。安装变换已对齐，关节限位、增益及场景仍有差异。Bench 保留现有的 Motrix 采样行为，刚体位姿相对积分后的关节状态可能滞后一个物理步。

## 2. 已知目标抬杯

在第二个终端运行。此组诊断沿用 Track 1 评测器，自定义了初态及判据，成绩单独报告。16 个起点来自两组 X、两组 Y 和四个偏航角。目标高度为 0.697 m，位置误差上限 15 mm，旋转误差上限 0.15 rad，连续 26 个评分样本，预算 10 秒。与 DexToolBench 原生关键点判据有差异。

```bash
.venv/bin/python -m baselines.simtoolreal.prepare_lift
.venv/bin/cbench eval track1 --dataset runs/str/lift/dataset.json \
  --physics-hz 600 --socket "$PWD/runs/str/policy.sock" --output-dir runs/str/lift
```

## 3. 语言翻杯与初态对照

本机实测使用 Qwen2.5-1.5B-Instruct 的 Q4_K_M GGUF，模型文件放在 `runs/pose_agent/qwen.gguf`。本地推理库放在 `runs/pose_agent/lib`。两者均不进 Git。新环境可用以下命令安装可选依赖，另将兼容的本地 GGUF 路径传给 `CBENCH_GGUF`。

```bash
uv pip install --python .venv/bin/python --target runs/pose_agent/lib \
  --no-deps llama-cpp-python==0.3.16 diskcache jinja2 markupsafe
```

```bash
export CBENCH_GGUF="$PWD/runs/pose_agent/qwen.gguf"
export PYTHONPATH="$PWD/runs/pose_agent/lib:$PWD"
TASK=tracks.track4_language_atomic.tasks.mug_flipping
.venv/bin/cbench prepare track4 --task-module "$TASK" --task mug_flipping \
  --arm kuka_iiwa_14 --hand sharpa --hand-side left --seed 7 --num-episodes 3 \
  --output-dir runs/str/flip
.venv/bin/python -m baselines.simtoolreal.prepare_flip \
  runs/str/flip/dataset.json runs/str/adjusted/dataset.json
for case_dir in runs/str/flip runs/str/adjusted; do
  .venv/bin/cbench eval track4 --task-module "$TASK" --dataset "$case_dir/dataset.json" \
    --agent baselines.pose_agent:PoseAgent --single-pass --physics-hz 600 \
    --socket "$PWD/runs/str/policy.sock" --output-dir "$case_dir" | tee "$case_dir/eval.log"
done
```

第一组使用指定臂手组合的默认工作台布局。第二组单独设置固定基座和训练关节初值，保持任务、随机物体、提示、预算与判据相同。基座相对桌面低 0.53 m，仅作为诊断。Agent 依据语言、物体名、公开起始朝向与可选技能生成结构化意图。JSON 语法约束和确定性几何计算无法保证动作可达或任务成功。输出意图和目标记录在 eval.log。

## 4. 验证

```bash
.venv/bin/python -m pytest -q tests/test_control_clock.py tests/test_standalone_worker.py
STR="$(realpath thirdparty/simtoolreal)"
PYTHONPATH="$PWD:$PWD/src:$STR:$STR/rl_games" "$STR/.venv_motrix/bin/python" \
  -m pytest -q baselines/simtoolreal/test_replay.py "$STR/dextoolbench/tests"
```

回放测试依赖原项目的 brush 资产与 Motrix 环境。测试在原生仿真中执行六步，逆序排列关节、改变世界系和物体参考点、交替翻转四元数符号，再逐项对照原生 140 维观测和 29 维目标。回放检验数据变换，独立闭环成绩还取决于实际物理模型和任务分布。
