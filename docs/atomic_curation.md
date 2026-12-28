# Track 1 原子技能数据清洗

在 `motphys` 的 `~/Controller-bench` 里执行。使用新的输出目录可保留不同规则下的运行结果。

```bash
.venv/bin/python -m controller_bench.data_pipeline.curate_atomic \
  --output datasets/processed/atomic_curation/v2
```

`--policy` 指定阈值和技能表，默认读 `configs/atomic_curation.json`。`--data-root` 默认是 `datasets`，`--h2r-suite` 默认指向 `~/h2r-bench/suites/set2-v0.0`。DexterHand 的 metadata 含 pickle，只对来源可信的官方原始下载运行。

| 输出 | 内容 |
| --- | --- |
| `sources.jsonl` | 源文件与 SHA-256、录制分组、无效帧、运动跳变和未保留帧数 |
| `segments.jsonl`、`trajectories/` | 连续轨迹及其索引，包含原始帧号、时间、手部关节旋转、世界系和 MANO 根坐标系的物体位姿 |
| `windows.jsonl` | S5/S6 候选、待复核窗口和测量证据 |
| `h2r_segments.jsonl` | Set 2 选段清单、上游排除原因和本地缺失输入 |
| `summary.json` | 运行规则、各来源计数和覆盖情况 |

帧区间采用零基、右开 `[start, stop)`。片段遇到源分段边界、无效帧或跳变时切开。DexterHand 按录制去重并优先使用原生 20 Hz 版本。DexHOI 保留 MANO 手姿和同录制的全部物体，以公开说明中的 400 Hz 标称频率计时。清洗结果保留源时间轴和坐标系信息，旋转使用连续符号的 `wxyz` 四元数。划分数据时按 `(dataset, split_group)` 分组，避免同一录制或同一 DexHOI 被试的重叠窗口跨集合。

## S1–S8 准入依据

| 技能 | 判断依据 | 当前覆盖 |
| --- | --- | --- |
| S1 单手抓起 | 桌面支撑 → 单手稳定抓持并离桌 | 等待轨迹和接触检查 |
| S2 双手抓起 | 桌面支撑 → 双手共持并离桌 | 等待轨迹和接触检查 |
| S3 放置释放 | 持物 → 物体稳定落座且撤手 | 等待轨迹和支撑检查 |
| S4 持物搬运 | 持续抓持并达到目标世界系 6D 位姿 | 等待轨迹和抓持检查 |
| S5 手内平移 | 单手持物，物体相对掌心显著平移，姿态基本稳定 | 产出候选 |
| S6 手内旋转 | 单手持物，物体相对掌心显著转动 | 产出候选 |
| S7 握型转换 | 持物期间发生握型或指端接触拓扑切换 | 拧螺母窗口进入复核 |
| S8 双手交接 | 单手持物 → 短暂双手共持 → 另一只手稳定持物 | 等待轨迹和接触检查 |

S5/S6 以源 MANO 根作为掌心刚体坐标的近似，距手的门槛只提供接近性证据。候选还需手—物接触、未掉落及起终态可达性检查才能进入 Track 1 评测。重叠滑窗保留在候选目录中。现有 Track 1 的评测输入独立于这个目录。

Set 2 清单来自 H2R-Bench 的 `feat/set2`，服务器核对的提交为 `167496d253ac4f7388408cf55e2b712434b2b3b0`。H2R 的 `included` 表示进入上游候选范围。整理器另外核对本地原始文件，文件齐全时标记 `pending_preprocess`，等待 H2R 的 demo 构建和 `readiness.json` 检查。

[H2R-Bench 预处理说明](https://github.com/DexRetargetBench/h2r-bench/blob/78a2a2d6748937b4bee966c7b93cb616b004a0ea/docs/preprocess.md) · [Set 2 选段清单](https://github.com/DexRetargetBench/h2r-bench/tree/167496d253ac4f7388408cf55e2b712434b2b3b0/suites/set2-v0.0) · [Atomic Skill 明细](https://motphys.feishu.cn/wiki/N2wZwxxVpi0jH7keTIMcyiManUc#doxcn5ieSbe99olT3cLEcybAMfc)
