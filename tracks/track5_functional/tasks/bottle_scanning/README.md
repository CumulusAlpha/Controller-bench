# Track 5 · 瓶子扫码

双臂任务 `bottle_scanning`。预算 550 步。左瓶、右扫码枪分别在 X = ±195 mm，Y 分别为 20、120 mm，各自扰动 ±5 mm。两物离桌，扫码枪局部负 X 光轴从正面打中瓶身条码，交点落在 40 × 48 mm 范围，距离 80–200 mm，法线夹角 ≤15°，连续 16 个采样点后自动扫码。

[场景与判据](task.py) · [脚本策略](policy.py) · [共享配置、资产与验证记录](../../../../docs/kitchen_tasks.md)

接近探针只验证双手能到达操作位置。是否完成任务以实际回合的评测报告为准。

在仓库根目录运行。加 `--idle` 可验证静置反例。

```bash
.venv/bin/python draft_scripts/run_bottle_scanning_demo.py --seed 7 --output-dir runs/bottle_scanning_7 --no-video
```
