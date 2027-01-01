# 钥匙开锁 · key_unlocking

Track 4 使用 [Wuji 2.2 浮动右手](../../README.md#wuji-浮动右手)。黄铜钥匙平放在锁旁的桌面，尺寸 51 × 24 × 2.2 mm，质量 11 g。钥匙尖端初始位置为 (0.068, 0.312, 0.00115) m。水平锁孔深 24 mm，槽底位于 (0, 0.38, 0.079) m。从手柄端沿世界 +Y 看向锁芯。按 seed 在 ±0.08 rad 内均匀采样偏角，分别加到平放钥匙的朝向和锁芯初始角度上。

[独立 MJCF](../../../../assets/tools/mjcf/key_unlocking.xml) 和[门板](../../../../assets/tools/mjcf/lock_panel.xml)使用[共用网格](../../../../assets/tools/meshes/turning/)。钥匙包含齿形、双面导槽、挂孔和压纹。碰撞使用薄盒近似钥匙片、肩部和匙柄，由钥匙片接触槽壁带动无电机的锁芯，限位 90°。开锁以锁芯转到解锁角度为准，未模拟齿形匹配、弹子、锁舌和开门。

- 钥匙先插入，锁芯再从初态顺时针净转 85°–95°，角速度 ≤0.25 rad/s，连续稳定 0.5 秒即成功。50 Hz 下需连续 26 个样本，预算 350 步。
- 接合要求插入深度 ≥20 mm，允许槽底 1.5 mm 的求解误差。尖端和孔口处的中心线偏差均 ≤1.5 mm，相对锁芯姿态误差 ≤6°。接合前锁芯偏转超过 5°、接合后脱出或钥匙尖端低于桌面 5 mm 均直接失败。反转、钥匙空转或转角不足均不能完成。缺少必要位姿或角速度时回合不计分。

在仓库根目录运行以下命令。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
out=runs/household/key_unlocking
.venv/bin/python draft_scripts/run_key_unlocking_demo.py --seed 7 --output-dir "$out/7"
.venv/bin/python draft_scripts/run_key_unlocking_demo.py --seed 7 --hold --no-video --output-dir "$out/idle"
.venv/bin/python -m pytest -q tests/test_turning.py
```

Motrix 上使用 `key_unlocking_park_hand`。seed 0–9 的工具引导诊断均通过，关闭引导后均超时。seed 7 从桌面抬起钥匙、对孔、插入、转动，第 276 步锁芯达到 90.00°，插入深度 23.50 mm。静置 350 步后仍未插入。未验证抓持或机械臂策略。
