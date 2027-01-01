# Track 4 — Single-arm manipulation

使用单臂执行语言指令。每个回合有一个物体位姿目标。默认按位姿误差和保持步数判定，具体任务还可检查接触、速度、释放或动作顺序。

- [马克杯翻转 · `mug_flipping`](tasks/mug_flipping/)
- [锤钉子 · `hammer_nail`](tasks/hammer_nail/)
- [马克杯挂架 · `mug_hanging`](tasks/mug_hanging/)
- [试管入架 · `tube_insert`](tasks/tube_insert/)

在仓库根目录运行。准备数据和评测时均通过 `--task-module` 显式加载任务包。以下示例用静置 Agent 检查场景和评分链路。

```bash
id=mug_flipping
mod=tracks.track4_language_atomic.tasks.$id
out=$(mktemp -d)
.venv/bin/cbench prepare track4 --task-module "$mod" --task "$id" --seed 7 --output-dir "$out"
PYTHONPATH="tests${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/cbench eval track4 --task-module "$mod" \
  --dataset "$out/dataset.json" --agent fixtures.tool_agent:WaitProbe --tool-mode s0 \
  --controller hold --backend motrix --max-steps 2 --output-dir "$out/idle"
```

每项任务的 `task.py` 定义场景和判据，`policy.py` 提供脚本策略。具体适用范围见各任务说明。
