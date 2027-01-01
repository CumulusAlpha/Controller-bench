# Track 4 · 马克杯翻转

单臂 UR5e + Wuji Hand 2.2 右手。倒扣杯的初始中心 X 为 −220 至 −180 mm，Y 为 565 至 605 mm。每回合最多 500 步。

[判据](task.py)要求第一帧杯口倒扣并贴桌，翻正后杯底在桌面范围内，底部间隙绝对值不超过 2 mm，倾角不超过 8°，线速度不超过 15 mm/s，角速度不超过 0.25 rad/s。连续保持 15 个采样点，允许平移和绕竖轴旋转。

[脚本策略](policy.py)读取杯子初始位置，通过两次掌心向下的推拨翻杯。末端轨迹按 seed 7 调整，未验证整个初态分布。边界位置的[关节回放测试](../../../../tests/test_mug_flipping.py)分别使用各自的第二次推拨参数。

在仓库根目录运行，结果保存在输出目录的 `eval_report.json` 和 `eval_report.md`。

```bash
.venv/bin/python draft_scripts/run_mug_flipping_demo.py --seed 7 --output-dir runs/mug_flipping_7
```
