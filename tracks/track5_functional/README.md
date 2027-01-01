# Track 5 — Dual-arm manipulation

使用双臂执行语言指令，场景配置为 `hand_mode="bimanual"`。任务根据物理状态和动作历史判分。拼板要求四块同时稳定入槽。

- [锅的搬运 · `pot_transport`](tasks/pot_transport/)
- [瓶子扫码 · `bottle_scanning`](tasks/bottle_scanning/)
- [锅铲搅拌 · `pan_stirring`](tasks/pan_stirring/)
- [水龙头接水 · `water_filling`](tasks/water_filling/)
- [双臂形状配对 · `shape_placement`](tasks/shape_placement/)

在仓库根目录运行。准备数据和评测时均通过 `--task-module` 显式加载任务包。以下示例用静置 Agent 检查场景和评分链路。

```bash
id=pot_transport
mod=tracks.track5_functional.tasks.$id
out=$(mktemp -d)
.venv/bin/cbench prepare track5 --task-module "$mod" --task "$id" --seed 7 --output-dir "$out"
PYTHONPATH="tests${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/cbench eval track5 --task-module "$mod" \
  --dataset "$out/dataset.json" --agent fixtures.tool_agent:WaitProbe --tool-mode s0 \
  --controller hold --backend motrix --max-steps 2 --output-dir "$out/idle"
```

每项任务的 `task.py` 定义场景和判据，`policy.py` 提供脚本策略。具体适用范围见各任务说明。
