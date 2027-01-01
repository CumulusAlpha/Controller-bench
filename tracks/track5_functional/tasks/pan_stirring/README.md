# Track 5 · 锅铲搅拌

双臂任务 `pan_stirring`。预算 650 步。锅中心 X 在 ±3 mm、Y 为 80 ±4 mm，锅铲斜放锅内，三块食材为独立自由刚体。左手扶锅，右手持长柄锅铲，铲面参考点在锅内半径 27–87 mm 的区域同向绕行一圈，至少两块不同食材与铲面接触且在锅坐标系中位移各 ≥20 mm。锅位移 ≤20 mm，倾角 ≤5°。失去接触或离开锅内有效区清空本圈记录，反向超过 0.015 rad 重新累计。

[场景与判据](task.py) · [脚本策略](policy.py) · [共享配置、资产与验证记录](../../../../docs/kitchen_tasks.md)

直柄锅铲版本已验证接近动作，完整抓握和搅拌成功率尚未验证。

在仓库根目录运行。加 `--idle` 可验证静置反例。

```bash
.venv/bin/python draft_scripts/run_pan_stirring_demo.py --seed 7 --output-dir runs/pan_stirring_7 --no-video
```
