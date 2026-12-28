# 将 Atomic Skill 数据接入 H2R-Bench Set 2

| 时钟 | 采样率 | 用途 |
| --- | --- | --- |
| Set 2 参考轨迹 | 30 Hz | `time_s[i] = i / 30`，含起始帧；整 1 秒窗口有 31 帧 |
| Set 2 MuJoCo 物理 | 300 Hz | 每个参考帧间隔对应 10 个物理步 |
| 控制器 | 由方法设置 | 控制周期必须是物理步长的正整数倍 |
| DexterHand | 清洗 20 Hz，H2R reader 60 Hz | 原生帧 `k` 对应官方插值版的帧 `3k` |
| DexHOI | 源数据标称 400 Hz | 用原始帧号建立源时钟 |

H2R 在物理时间上重采样，位置采用线性插值，四元数采用 SLERP。位置单位为米，角度单位为弧度，四元数顺序为 `wxyz`，世界系为右手系、+Z 向上。DexHOI 读取右手 MANO 关节旋转、形状和根位姿，GLB 网格从毫米转换到米。DexterHand 沿用 H2R 官方左手 reader 和刚体资产。DexHOI 的单刚体场景采用 80 g 名义质量和物体凸包惯量。两套数据都将托底平面设在手部原点或物体包围范围下方 0.30 m。

从源运动生成的 `reference.npz` 包含世界系物体位姿、手腕位姿、MANO 关节与网格。H2R 还会生成 `scene.xml`、碰撞资产、`readiness.json` 和校验清单。通过 H2R 的物理检查后，demo 可与机器手资产组成 task，再由 `suite.json` 索引。S5/S6 及源录制分组留在 profile 的来源记录和 `profiles.jsonl`，供筛选和数据划分使用。

[Set 2 采样配置](https://github.com/DexRetargetBench/h2r-bench/blob/167496d253ac4f7388408cf55e2b712434b2b3b0/suites/set2-v0.0/preprocess/config.yaml) · [MuJoCo 配置](https://github.com/DexRetargetBench/h2r-bench/blob/167496d253ac4f7388408cf55e2b712434b2b3b0/suites/set2-v0.0/physics/mujoco.yaml) · [H2R 包格式](https://github.com/DexRetargetBench/h2r-bench/blob/167496d253ac4f7388408cf55e2b712434b2b3b0/docs/formats.md)

## 生成候选配置

在 `motphys:~/Controller-bench` 执行。已有首轮导入配置放在 `datasets/processed/h2r_atomic/v1/`。

```bash
cd ~/Controller-bench
PYTHONPATH="$HOME/h2r-bench/src:$HOME/h2r-bench/packages/h2r-io/src" \
  .venv/bin/python -m controller_bench.data_pipeline.prepare_h2r \
  --output datasets/processed/h2r_atomic/v2
```

可用 `--limit-per-skill 2` 每个数据集每项技能抽取两个候选做构建检查。生成目录包含 H2R 独立检出、各来源的 profile、`profiles.jsonl` 和汇总。原始清洗目录、源数据和 H2R checkout 供导入器读取。

## 构建 H2R demo 与 suite

将 `H2R_MANO_ROOT` 设为包含授权版 `MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl` 的目录，然后在生成的 H2R 检出中运行原生命令。

```bash
cd ~/Controller-bench/datasets/processed/h2r_atomic/v1/h2r-bench
export PYTHONPATH="$PWD/src:$PWD/packages/h2r-io/src"
export H2R_DEXTERHAND_ROOT="$HOME/Controller-bench/datasets/raw/dexterhand"
export H2R_DEXHOI_ROOT="$HOME/Controller-bench/datasets/raw/dexhoi"
export H2R_MANO_ROOT=/absolute/path/to/mano/models
h2r="$HOME/h2r-bench/.venv/bin/h2r-bench"

"$h2r" preprocess-human-demo suite_version=set2-v0.0 dataset=dexterhand \
  profile=Cuboid_00__1334_1355__s6

"$h2r" prepare-suite suite_version=set2-v0.0 suite=atomic \
  'suite.datasets.dexterhand=[Cuboid_00__1334_1355__s6]' '~suite.datasets.dexhoi'
```

个别样本完成后可检查其 `readiness.json`。扩大构建范围时，可以用相同的 Hydra 列表参数明确选入复核过的 profile。`suite=atomic` 选择新数据，`suite=with_atomic` 同时选择 Set 2 的 HOT3D、TACO、OakInk-v2 与新数据。构建合并套件时按 Set 2 数据说明配置各原始数据根目录。两套配置均使用 Set 2 的 Sharpa Wave 机器手和物理参数。

[H2R 预处理和 MANO 文件说明](https://github.com/DexRetargetBench/h2r-bench/blob/167496d253ac4f7388408cf55e2b712434b2b3b0/docs/preprocess.md)
