# 资产目录

各类目使用 `mjcf/` 存放 XML，使用 `meshes/` 存放配套网格。
复制资产时请一起复制这两个目录，保留相对位置。一个 XML 可以引用多个网格，多个模型也可以共用网格。

| 类目 | 内容 |
| --- | --- |
| `robots` | 机器人模型和网格。模型入口见 `configs/robots/*.yaml`，Wuji 2.2 右手由场景组装器挂载。 |
| `mano` | 左右手中立姿态的静态预览。参数文件和许可证见 [MANO 说明](mano/README.md)。 |
| `tools_and_scenes` | `mjcf/hammer_nail.xml` 可单独打开，包含工作台、锤子和钉子。 |
| `primitives` | 预留。当前基本形状由场景组装器直接生成。 |
| `grasp_library` | 预留。当前没有独立抓取模型。 |

锤钉预览由 Track 5 的 seed 7 场景导出，不含机器人。运行时仍按任务的 seed
生成场景。修改锤子外形或场景后，在仓库根目录执行
`.venv/bin/python draft_scripts/build_hammer_meshes.py` 可同步生成 STL 和 XML。

新增资产时，请将 MJCF 的 `compiler meshdir` 写成相对于 XML 所在目录的路径。
例如 `tools_and_scenes/mjcf/hammer_nail.xml` 使用 `../meshes/hammer_nail`。
在仓库根目录运行 `.venv/bin/python -m pytest tests/test_asset_layout.py` 可检查配对和路径。

## 机器人入口

仓库只保留两套机器人资源。

| 资源 | 入口 |
| --- | --- |
| `ur5e` | `robots/mjcf/ur5e/ur5e.xml`，只包含 UR5e 机械臂网格 |
| `wuji2` | `robots/mjcf/wuji2/right.xml`，只包含 Wuji Hand 2.2 右手网格 |

`configs/robots/ur5e_wuji2.yaml` 是二者的运行时装配配置。装配器加载独立的 UR5e MJCF，再挂载 `wuji2/right.xml`。设置 `WUJI2_MODEL_DIR` 可以改用外部 `hand2_2` 目录。

各机器人子目录下的 `SOURCE.md` 记录资产来源。
