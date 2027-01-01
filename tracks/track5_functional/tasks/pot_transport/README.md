# Track 5 · 锅的搬运

双臂任务 `pot_transport`。预算 550 步。锅中心 X 在 ±4 mm、Y 在 −61 至 −53 mm。双手分别握住两侧，锅底最低点抬起至少 30 mm，离桌搬运期间倾角 ≤5°。锅底接触桌面，距目标 (0, 158) mm 不超过 20 mm，底面中心高度误差 ≤2 mm，稳定 26 个采样点。允许继续持锅。

[场景与判据](task.py) · [脚本策略](policy.py) · [共享配置、资产与验证记录](../../../../docs/kitchen_tasks.md)

接近探针只验证双手能到达操作位置。是否完成任务以实际回合的评测报告为准。

在仓库根目录运行。加 `--idle` 可验证静置反例。

```bash
.venv/bin/python draft_scripts/run_pot_transport_demo.py --seed 7 --output-dir runs/pot_transport_7 --no-video
```
