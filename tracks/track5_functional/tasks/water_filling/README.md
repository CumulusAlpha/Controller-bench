# Track 5 · 水龙头接水

双臂任务 `water_filling`。预算 620 步。空杯初始 XY 为 (−180, 62 ±3) mm，出水口位于 (−55, 45, 218) mm。左手至少两指持杯，杯口对准出水口下方，水平偏差 ≤18 mm、倾角 ≤5°。右手将侧方十字手轮的上辐杆向桌前拨动开阀，杯内达到 150 ±10 mL 时反向关阀。开关阀都检查右手接触，期间左手须持续持杯。洒出超过 5 mL 或杯内超过 160 mL 立即失败。关阀后等在途的水全部落下，保持对准、直立、水量合格和稳定 26 个采样点。

[场景与判据](task.py) · [脚本策略](policy.py) · [共享配置、资产与验证记录](../../../../docs/kitchen_tasks.md)

运行前按[水龙头与粒子水](../../../../docs/kitchen_tasks.md#十字水龙头与粒子水)安装 Wuji Bench 和 Warp。脚本支持 UR5e + Wuji2，使用固定时序控制阀门。

在仓库根目录运行。加 `--idle` 可验证静置反例。

```bash
.venv/bin/python draft_scripts/run_water_filling_demo.py --seed 7 --output-dir runs/water_filling_7 --no-video
```
