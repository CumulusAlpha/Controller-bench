# 螺丝刀拧螺丝 · screw_driving

Track 4 使用 [Wuji 2.2 浮动右手](../../README.md#wuji-浮动右手)。螺丝已旋入固定在木块里的黄铜螺套，一字刀头已入槽。初始螺丝头下表面中心为 (0, 0.38, 0.04125) m。按 seed 在 ±0.08 rad 内均匀采样工具和螺丝的同步偏转角。手停在工作区外。

[独立 MJCF](../../../../assets/tools/mjcf/screw_driving.xml) 与[夹具](../../../../assets/tools/mjcf/screw_jig.xml)使用[封闭网格](../../../../assets/tools/meshes/turning/)。M8 盘头螺丝的杆长 25 mm、头径 14.5 mm，右旋螺距 1.25 mm，一字刀口宽 11 mm、厚 1.65 mm，前端有 0.1 mm 倒角。刃口平行段长 3.5 mm，经 13 mm 曲面平滑过渡到直径 6 mm 的圆杆。刀头和刀杆共用[一体网格](../../../../assets/tools/meshes/turning/blade.stl)。内外牙均按螺旋曲面建模。参照 [MotrixSim 螺纹接触示例](https://motrixsim.readthedocs.io/en/latest/user_guide/kinematics/geometry/sdf.html#thread-contact-in-a-bolt-and-two-nuts)，使用 `type="sdf"` 并在 Motrix CPU 加载时从 STL 构建距离场。无需另附距离场文件。

- 螺套网格在径向放大 3.5% 留出求解间隙。保留 SDF 与 SDF 的接触，另用 MJCF 等式约束耦合转轴和轴向滑轨，稳定毫米级螺距。该模型适合拧入判据检查，未验证单靠牙面接触进给、攻丝、拧紧力矩或滑牙。
- Motrix 可能提示 SDF 与场景中的平面和手部凸包不支持碰撞。刀口使用盒形碰撞体，工作区远离地面和手。诊断在原生后端验证两侧的 SDF 类型，分别记录刀口接触步数和内外牙接触步数。
- 从刀柄端看，螺丝顺时针净转 ≥180°、下沉 ≥2 mm、角速度 ≤0.25 rad/s，连续满足 0.5 秒即成功。按螺距下沉 2 mm 约需 1.6 圈，因此指令引导转两圈。测量使用有符号转轴坐标和实际轴向位移，支持跨整圈，不累计往返路径。空转、反转、仅下压或转动未稳均不能完成。工具原点低于桌面 5 mm 判掉落。缺少必要位姿、转轴坐标或角速度时回合不计分。50 Hz 下需连续 26 个样本，预算 350 步。

在仓库根目录运行以下命令。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
out=runs/household/screw_driving
.venv/bin/python draft_scripts/run_screw_driving_demo.py --seed 7 --output-dir "$out/7"
.venv/bin/python draft_scripts/run_screw_driving_demo.py --seed 7 --hold --no-video --output-dir "$out/idle"
.venv/bin/python -m pytest -q tests/test_turning.py
```

Motrix 上使用 `screw_driving_park_hand`。seed 0–9 的工具引导诊断均通过，关闭引导后均超时。seed 7 在第 268 步达到 790.34°、2.76 mm，238 步测得刀口接触，264 步测得螺纹接触。静置 350 步后漂移约 1.81°、0.02 mm。未验证抓持或机械臂策略。
