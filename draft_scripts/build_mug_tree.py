"""Rebuild the turned oak mug tree. All profile dimensions are in millimetres."""

import xml.etree.ElementTree as ET
from math import atan2, cos, sin
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1] / "assets/tools"
MESH = ROOT / "meshes/mug_tree"


def vec(xyz):
    return " ".join(f"{v:.8g}" for v in xyz)


def build():
    MESH.mkdir(parents=True, exist_ok=True)
    xml = ET.Element("mujoco", model="oak_mug_tree")
    ET.SubElement(xml, "compiler", angle="radian", meshdir="../meshes/mug_tree")
    asset = ET.SubElement(xml, "asset")
    body = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name="mug_tree", pos="0.075 0.575 0")

    def profile(name, rings):
        mesh = trimesh.creation.revolve(np.array(rings, dtype=float) / 1000, sections=64)
        assert mesh.is_volume
        mesh.export(MESH / (name + ".stl"))
        ET.SubElement(asset, "mesh", name="oak_" + name, file=name + ".stl")

    def visual(name, grain, **kw):
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh="oak_" + name,
            rgba=grain,
            contype="0",
            conaffinity="0",
            mass="0",
            **kw,
        )

    def collider(name, shape, size, **kw):
        ET.SubElement(
            body,
            "geom",
            type=shape,
            name=name,
            size=size,
            rgba="0 0 0 0",
            solref="0.004 1",
            friction="0.9 0.005 0.0001",
            **kw,
        )

    profile("foot", [(0, 0), (92, 0), (95, 1), (96, 3), (96, 12), (95, 14), (92, 16), (88, 17), (0, 17)])
    profile(
        "post",
        [
            (0, 16),
            (20, 16),
            (20, 20),
            (18, 23),
            (15, 25),
            (14, 34),
            (14, 360),
            (13.8, 363),
            (13, 364),
            (11, 365),
            (0, 365),
        ],
    )
    profile("peg", [(0, 0), (6, 0), (6, 138), (5.7, 139.5), (5, 140.5), (3, 141), (0, 141)])
    visual("foot", "0.69 0.43 0.20 1")
    visual("post", "0.79 0.55 0.29 1")
    collider("tree_foot", "cylinder", "0.096 0.0085", pos="0 0 0.0085")
    collider("tree_post", "cylinder", "0.014 0.174", pos="0 0 0.191")
    for z, r, h in [(0.004, 0.0962, 0.001), (0.022, 0.020, 0.002), (0.353, 0.0141, 0.0009)]:
        ET.SubElement(
            body,
            "geom",
            type="cylinder",
            pos=vec([0, 0, z]),
            size=vec([r, h]),
            rgba="0.48 0.27 0.11 1",
            contype="0",
            conaffinity="0",
        )
    for level, z in [("lower", 0.143), ("upper", 0.293)]:
        for side, sign in [("left", -1), ("right", 1)]:
            # Endpoints describe the capsule centre line, including its buried root.
            angle = atan2(sign * 0.127, 0.046)
            start = np.array([0, 0, z])
            end = start + 0.135 * np.array([sin(angle), 0, cos(angle)])
            visual(
                "peg", "0.84 0.61 0.34 1", pos=vec(start), quat=vec([cos(angle / 2), 0, sin(angle / 2), 0])
            )
            collider(f"peg_{level}_{side}", "capsule", "0.006", fromto=vec([*start, *end]))
    ET.indent(xml)
    (ROOT / "mjcf/mug_tree.xml").write_text(ET.tostring(xml, encoding="unicode") + "\n")


if __name__ == "__main__":
    build()
