"""Rebuild the self-contained lab from the vendored DexBioLab MJCF and CAD (millimetres)."""

import xml.etree.ElementTree as ET
from math import atan2, cos, sin, sqrt
from pathlib import Path

import numpy as np
import trimesh

TOOLS = Path(__file__).resolve().parents[1] / "assets/tools"
MESH = TOOLS / "meshes/dexbiolab"
SRC = TOOLS / "mjcf/dexbiolab"


def vec(values):
    return " ".join(f"{v:.10g}" for v in values)


def mm(values):
    return vec(np.asarray(values) / 1000)


def collider(body, name, pos, size, **extra):
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="box" if len(size) == 3 else "cylinder",
        pos=mm(pos),
        size=mm(size),
        group="3",
        rgba="0 0 0 0",
        **extra,
    )


def plate(body):
    # Match the actual polygon chords, including their phase, on both sizes of hole.
    mesh = trimesh.load(MESH / "upper_plane_visual.obj")
    top = mesh.vertices[mesh.vertices[:, 2] == 30, :2]
    holes = [(x, y, 15) for y in (-18, 18) for x in range(-72, 73, 36)]
    holes += [(x, y, 8.5) for y in (-36, 0, 36) for x in range(-90, 91, 36)]
    for i, (x, y, r) in enumerate(holes):
        delta = top - [x, y]
        rim = delta[np.isclose(np.linalg.norm(delta, axis=1), r)]
        assert len(rim) == (29 if r == 15 else 22)
        rim = rim[np.argsort(np.arctan2(rim[:, 1], rim[:, 0]))]
        if r == 15:
            ET.SubElement(
                body,
                "site",
                name=f"slot_{i // 5 + 1}_{i % 5 + 1}",
                pos=mm([x, y, 30]),
                size=".001",
                rgba="0 0 0 0",
            )
        for j, (a, b) in enumerate(zip(rim, np.roll(rim, -1, axis=0))):
            mid = (a + b) / 2
            angle = atan2(mid[1], mid[0])
            n = mid / np.linalg.norm(mid)
            # Each box extends out into solid plate only; nearest ligament is 1.956 mm.
            center = mid + 0.88 * n + [x, y]
            collider(
                body,
                f"rim_{i}_{j}",
                [*center, 28],
                [0.88, np.linalg.norm(a - b) * 0.62, 2],
                quat=vec([cos(angle / 2), 0, 0, sin(angle / 2)]),
            )

    # Complete the web outside the circular cutouts. Each 1 mm strip overlaps the rim.
    idx = 0
    for y in range(-48, 48):
        left = -102.5
        cuts = []
        for cx, cy, r in holes:
            dy = max(abs(y + 0.5 - cy) - 0.5, 0)
            if dy < r:
                dx = sqrt(r * r - dy * dy)
                cuts.append((cx - dx, cx + dx))
        for lo, hi in sorted(cuts) + [(102.5, 102.5)]:
            if lo > left:
                collider(body, f"web_{idx}", [(left + lo) / 2, y + 0.5, 28], [(lo - left) / 2, 0.5, 2])
                idx += 1
            left = max(hi, left)


def lab(world, assets):
    # Display-only architecture outside the manipulation area.
    def prop(pos, size, color):
        mask = "1" if pos[1] < 800 else "0"
        ET.SubElement(
            world,
            "geom",
            type="box" if len(size) == 3 else "cylinder",
            pos=mm(pos),
            size=mm(size),
            rgba=color + " 1",
            contype=mask,
            conaffinity=mask,
            group="2",
        )

    white, teal, blue, slate = ".83 .89 .9", ".08 .45 .48", ".12 .27 .42", ".16 .23 .29"
    prop([0, 1420, 1200], [4200, 40, 1350], ".65 .76 .79")
    prop([0, 1180, 335], [2250, 210, 385], white)
    prop([0, 1170, 740], [2250, 245, 20], slate)
    for i in range(-7, 8):
        x = i * 400
        prop([x, 960, 325], [196, 12, 370], blue)
        prop([x, 937, 630], [65, 12, 7], white)
        prop([x, 1240, 1630], [199, 140, 265], slate)
        prop([x, 1085, 1630], [195, 14, 261], white)
        prop([x, 1068, 1410], [60, 8, 6], teal)
    prop([0, 1335, 1080], [2250, 80, 12], white)
    prop([0, 1370, 1130], [2250, 10, 18], teal)
    # One hollow bottle profile with a rolled heel, a rounded shoulder and a neck.
    # The label and its stripe are thin sleeves so the glass stays clear above and below them.
    heights = [112, 156, 92, 132]
    profile = [
        [0, 0],
        [33, 0],
        [36, 1],
        [37.6, 3],
        [38, 6],
        [38, 88],
        [37, 92],
        [34, 96],
        [25, 102],
        [21, 106],
        [21, 124],
        [18, 124],
        [18, 105],
        [22, 101],
        [32, 94],
        [35, 90],
        [36, 87],
        [36, 7],
        [35, 5],
        [32, 4],
        [0, 4],
    ]
    trimesh.creation.revolve(profile, sections=48).export(MESH / "lab_bottle.stl")
    for height in heights:
        ET.SubElement(
            assets,
            "mesh",
            name=f"bottle_{height}",
            file="lab_bottle.stl",
            scale=vec([0.001, 0.001, (height + 12) / 124000]),
        )
    for name, r, half in [("label", 38.4, 16), ("band", 38.9, 2.5)]:
        ring = [[r - 0.3, -half], [r, -half], [r, half], [r - 0.3, half], [r - 0.3, -half]]
        trimesh.creation.revolve(ring, sections=48).export(MESH / f"lab_{name}.stl")
        ET.SubElement(assets, "mesh", name=f"bottle_{name}", file=f"lab_{name}.stl", scale=".001 .001 .001")
    for shelf, y in [(760, 1110), (1092, 1310)]:
        for i in (0, 1, 2, 3, 6, 7, 9, 10, 11, 14):
            x = 110 * (i - 7) + 55 * (i // 5) + (80 if shelf > 800 else 0)
            # Leave a sightline behind the tube in both close-up views.
            if shelf == 760 and i in (6, 7):
                x = -285 if i == 6 else -50
            height = heights[i % 4]
            glass = ".58 .27 .08 .32" if i % 4 == 0 else ".78 .94 1 .13"
            for part, z, rgba in [
                (str(height), 0, glass),
                ("label", height * 0.43, white + " 1"),
                ("band", height * 0.43 + 10, teal + " 1"),
            ]:
                ET.SubElement(
                    world,
                    "geom",
                    type="mesh",
                    mesh=f"bottle_{part}",
                    pos=mm([x, y, shelf + z]),
                    rgba=rgba,
                    contype="0",
                    conaffinity="0",
                    group="2",
                )
            prop([x, y, shelf + height + 21], [25, 10], [blue, teal, ".87 .42 .12"][i % 3])
    # A pair of tip boxes and a benchtop instrument at the far end of the table.
    for x in (432, 547):
        prop([x, 595, 795], [49, 65, 21], teal)
        prop([x, 595, 835], [49, 65, 19], ".62 .82 .88")
        prop([x, 595, 815], [50, 66, 3], white)
    prop([-453, 530, 845], [125, 115, 71], white)
    prop([-453, 530, 920], [126, 116, 10], blue)
    prop([-453, 530, 936], [92, 6], teal)
    prop([-485, 413, 850], [52, 3, 21], slate)
    prop([-485, 409, 850], [30, 2, 10], ".12 .75 .77")
    for x in (-381, -356):
        prop([x, 411, 850], [8, 5, 8], teal)


def build():
    # ObjectPart mesh assets have no scale attribute. Bake the visual transforms once.
    tube = ET.parse(SRC / "centrifuge_50ml.xml")
    for part in ("body", "cap"):
        node = tube.find(f"asset/mesh[@name='centrifuge_50ml_screw_{part}-visual']")
        m = trimesh.load(MESH / node.get("file"))
        m.apply_scale(0.001)
        if part == "cap":
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
            m.apply_translation([0, 0, 0.11965])
        m.export(MESH / f"tube_{part}_m.stl")

    root = ET.parse(SRC / "simple_table.xml").getroot()
    root.remove(root.find("default"))
    for material in root.findall("asset/material"):
        material.attrib.pop("shininess", None)
        material.set("reflectance", "0")
    root.set("model", "tube_lab")
    root.find("asset/material[@name='vention_white']").set("rgba", ".65 .73 .77 1")
    root.find("compiler").set("meshdir", "../meshes/dexbiolab")
    world = root.find("worldbody")
    table = world.find("body")
    table.attrib = {"name": "vention_table", "pos": "0 .32 -.05"}
    for g in table:
        if g.attrib.pop("class", None):
            g.attrib.update(
                name="bench_table",
                condim="6",
                priority="2",
                solref=".004 1",
                size=".652 .409 .023",
                pos="0 0 .801",
                friction=".85 .005 .0001",
                rgba="0 0 0 0",
                group="3",
            )
        else:
            g.attrib.update(contype="0", conaffinity="0", group="2")
    rack = ET.parse(SRC / "centrifuge_10slot.gen.xml")
    root.find("asset").extend(rack.findall("asset/*"))
    body = ET.SubElement(world, "body", name="tube_rack", pos=".123 .54 .804")
    body.extend(rack.findall("worldbody/body/geom[@type='mesh']"))
    collider(body, "rack_floor", [0, 0, -25.5], [102.5, 48, 1.5])
    for i, x in enumerate([-72, 72]):
        for j, y in enumerate([-40.5, 40.5]):
            collider(body, f"post_{i}_{j}", [x, y, 0], [4, 30])
    plate(body)
    lab(world, root.find("asset"))
    ET.indent(root)
    ET.ElementTree(root).write(TOOLS / "mjcf/tube_lab.xml", encoding="unicode")

    # Standalone MJCF for asset inspection. Runtime uses the same ObjectSpec.
    from random import Random

    from controller_bench.core.scene import build_object_element
    from controller_bench.core.types import Pose6D
    from tracks.track4_language_atomic.tasks.tube_insert.task import _tube

    spec = _tube(Random(0))
    spec.initial_pose = Pose6D(pos=[0, 0, 0])
    meshes, tube_body = build_object_element(spec)
    xml = ET.Element("mujoco", model="tube")
    ET.SubElement(xml, "compiler", angle="radian", meshdir="../meshes/dexbiolab")
    for mesh in meshes:
        mesh.set("file", Path(mesh.get("file")).name)
    ET.SubElement(xml, "asset").extend(meshes)
    ET.SubElement(xml, "worldbody").append(tube_body)
    ET.indent(xml)
    ET.ElementTree(xml).write(TOOLS / "mjcf/tube.xml", encoding="unicode")


if __name__ == "__main__":
    build()
