# 资产目录

各类目使用 `mjcf/` 存放 XML，使用 `meshes/` 存放配套网格。
复制资产时请一起复制这两个目录，保留相对位置。一个 XML 可以引用多个网格，多个模型也可以共用网格。

| 类目 | 内容 |
| --- | --- |
| `robots` | 机械臂模型在 `mjcf/arm/`，灵巧手模型在 `mjcf/hand/`。模型入口见 `configs/arms/*.yaml` 和 `configs/robots/*.yaml`。 |
| `mano` | 左右手中立姿态的静态预览。参数文件和许可证见 [MANO 说明](mano/README.md)。 |
| `tools` | `mjcf/hammer_nail.xml` 可单独打开，包含工作台、锤子和钉子。 |
| `primitives` | 预留。当前基本形状由场景组装器直接生成。 |
| `grasp_library` | 预留。当前没有独立抓取模型。 |

锤钉预览由 Track 5 的 seed 7 场景导出，不含机器人。运行时仍按任务的 seed
生成场景。修改锤子外形或场景后，在仓库根目录执行
`.venv/bin/python draft_scripts/build_hammer_meshes.py` 可同步生成 STL 和 XML。

新增资产时，请将 MJCF 的 `compiler meshdir` 写成相对于 XML 所在目录的路径。
例如 `tools/mjcf/hammer_nail.xml` 使用 `../meshes/hammer_nail`。
在仓库根目录运行 `.venv/bin/python -m pytest tests/test_asset_layout.py` 可检查配对和路径。

## 机器人入口

| 资源 | 入口 | 来源和许可证 |
| --- | --- | --- |
| UR5e | `robots/mjcf/arm/ur5e/ur5e.xml` | 已有机械臂模型 |
| KUKA iiwa 14 | `robots/mjcf/arm/kuka_iiwa_14/iiwa14.xml` | [Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/kuka_iiwa_14) · [BSD 3-Clause](robots/meshes/kuka_iiwa_14/LICENSE) |
| Flexiv Rizon 4 | `robots/mjcf/arm/flexiv_rizon4/flexiv_rizon4.xml` | [Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/flexiv_rizon4) · [Apache 2.0](robots/meshes/flexiv_rizon4/LICENSE) |
| Wuji Hand 2.2 | `robots/mjcf/hand/wuji2/{left,right}.xml` | 可用 `WUJI2_MODEL_DIR` 指向外部 hand2_2 目录 |
| Sharpa Wave | `robots/mjcf/hand/sharpa/{left,right}.xml` | [模型说明](../docs/arm_actions.md) |

KUKA 和 Flexiv 使用 MuJoCo Menagerie 的 Git 树 `75baad4273c9baa79bbafd158a96098831a96b3a`。
保留原始网格及各自许可证。两个 XML 均修改了网格路径，去掉 Motrix 忽略的高光属性。
KUKA 显式声明关节轴，将仿射执行器改写为等增益位置执行器。
Flexiv 将继承自关节的控制范围展开成显式数值，保留各连杆的重力补偿。

运行时由 [臂手配置](../docs/arm_actions.md) 指定安装变换、共享手腕位置和默认关节角。
