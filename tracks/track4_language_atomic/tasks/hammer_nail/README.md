# Track 4 · 锤钉子

单臂 UR5e + Wuji Hand 2.2 右手。锤子平放在木桌上，钉子在木块中心附近沿 X 和 Y 各随机偏移 ±4 mm。预算 200 步。[Track 6](../../../track6_video_conditioned/) 复用同一个插件。

[判据](task.py)依次检查整把锤子离桌至少 40 mm、橙色锤面对准、向下击中钉帽、钉子下沉和锤面撤离。钉子下沉 25–31.5 mm，横向偏移不超过 1 mm，速度不超过 5 mm/s，锤面离钉帽至少 16 mm，连续保持 10 个采样点。单独把钉子摆到目标高度无法通过。

[旧策略](policy.py)只支持旧版托架初态。当前平放场景提供静置和自由落锤诊断，未验证完整的抓取、敲击和撤离策略。下列命令在仓库根目录运行。

```bash
.venv/bin/python draft_scripts/run_hammer_nail_demo.py --seed 7 --output-dir runs/hammer_nail_7 --probes --no-video
.venv/bin/python -m pytest -q tests/test_hammer_nail.py
```
