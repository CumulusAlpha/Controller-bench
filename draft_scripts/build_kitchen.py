"""Rebuild the utensil surfaces, mixer and preview MJCF. Drawing dimensions in mm.

Rebuilding the three slots requires manifold3d in addition to trimesh.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1] / "assets/tools"
OUT = ROOT / "meshes/kitchen"


def loft(rings):
    points = np.asarray(rings)
    rows, n, _ = points.shape
    faces = []
    for i in range(rows - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces.extend([(a, b, b + n), (a, b + n, a + n)])
    last = (rows - 1) * n
    for j in range(1, n - 1):
        faces.extend([(0, j + 1, j), (last, last + j, last + j + 1)])
    mesh = trimesh.Trimesh(points.reshape(-1, 3) * 0.001, faces)
    mesh.fix_normals()
    return mesh


def along_x(rows, power=0.7):
    angle = np.arange(32) * np.pi / 16
    c, s = np.cos(angle), np.sin(angle)
    y, z = np.sign(c) * abs(c) ** power, np.sign(s) * abs(s) ** power
    return loft(
        [np.stack([np.full(32, x), width * y, h + thick * z], axis=1) for x, h, width, thick in rows]
    )


def save(name, mesh):
    assert mesh.is_volume, name
    mesh.export(OUT / (name + ".stl"))


def arc(radius, thickness):
    a = np.linspace(0, np.pi, 61)[:, None]
    t = np.arange(32) * np.pi / 16
    r = radius + thickness * np.cos(t)
    return loft(
        np.stack(
            [r * np.cos(a), np.broadcast_to(thickness * np.sin(t), (len(a), 32)), r * np.sin(a)], axis=2
        )
    )


def bottle_label():
    """Wrap the paper and print around the 32 mm barrel, preserving their frontal projection."""

    def strip(left, right, half_height, inner, outer, corner=0):
        # Each ring is a vertical cross section through the thin sheet.
        rings = []
        for y in np.linspace(left, right, int(np.ceil((right - left) / 0.5)) + 1):
            inset = max(0, corner - min(y - left, right - y))
            z = half_height - corner + np.sqrt(corner**2 - inset**2)
            back, front = np.sqrt(np.array([inner, outer]) ** 2 - y**2)
            rings.append([(back, y, -z), (front, y, -z), (front, y, z), (back, y, z)])
        return loft(rings)

    save("label", strip(-24, 24, 29, 31.94, 32.16, corner=2))
    bars = []
    for i, width in enumerate([1, 2, 1, 3, 1, 1, 2, 2, 1, 3, 2, 1, 1, 3, 2, 1]):
        y = (i - 7.5) * 2.55
        bars.append(strip(y - width * 0.32, y + width * 0.32, 24, 32.12, 32.28))
    save("barcode", trimesh.util.concatenate(bars))


def beech_handle():
    # Section radii of the turned grip. Use the same profile for the subtle grain inlays.
    profile = np.array(
        [
            (-74, 11),
            (-72, 12),
            (-65, 12.6),
            (-32, 12.8),
            (4, 12.4),
            (40, 13.4),
            (59, 13.6),
            (64, 13),
            (68, 11),
            (71, 7),
            (72, 3),
        ]
    )
    save("beech", along_x([(x, 0, r, r) for x, r in profile], power=1))
    rng = np.random.default_rng(7)
    grain = []
    for i in range(32):
        start, end = rng.uniform(-71, 0), rng.uniform(10, 66)
        x = np.linspace(start, end, 20)
        r = np.interp(x, *profile.T)
        t = np.linspace(0, np.pi, len(x))
        mid = i * np.pi / 16 + 0.09 * np.sin(x / 19 + i // 5) + 0.035 * np.sin(x / 9 + i)
        w = rng.uniform(0.019, 0.055) * (0.12 + np.sin(t))
        a = np.stack([mid - w, mid + w, mid + w, mid - w], axis=1)
        radius = r[:, None] + [-0.22, -0.22, 0.09, 0.09]
        grain.append(
            loft(
                np.stack(
                    [np.broadcast_to(x[:, None], a.shape), radius * np.cos(a), radius * np.sin(a)], axis=2
                )
            )
        )
    save("grain", trimesh.util.concatenate(grain))
    save(
        "ferrule",
        along_x(
            [
                (-87, 0, 9, 9),
                (-86, 0, 10.7, 10.7),
                (-84, 0, 11, 11),
                (-76, 0, 11, 11),
                (-75, 0, 11.6, 11.6),
                (-73.5, 0, 11.6, 11.6),
            ],
            power=1,
        ),
    )


def skillet():
    # Match the 6 mm floor and 115 mm inner radius of the contact shell.
    profile = [
        (0, 0),
        (99, 0),
        (105, 0.5),
        (110, 2),
        (114, 5),
        (116, 9),
        (117, 15),
        (119, 47),
        (120, 48),
        (120, 50),
        (119, 51),
        (116, 51),
        (115, 50),
        (114, 16),
        (113, 12),
        (111, 9),
        (108, 7),
        (104, 6),
        (0, 6),
    ]
    save("skillet", trimesh.creation.revolve(np.asarray(profile) * 0.001, sections=96))
    save(
        "socket",
        along_x(
            [
                (116.5, 34, 17, 12),
                (120, 34, 17, 12),
                (124, 35, 15, 11),
                (129, 38, 11, 10),
                (140, 42, 9, 9),
            ],
            power=0.85,
        ),
    )


def slotted_turner():
    from tracks.track5_functional.tasks.pan_stirring.task import turner_axis

    def shaft(distance):
        x, _, z = turner_axis(distance * 0.001)
        return (x * 1000, z * 1000, 7.2, 6.8)

    blade = along_x(
        [
            (-37, 1, 24, 0.8),
            (-36, 1.3, 28, 1.2),
            (-33, 2, 31, 2),
            (-25, 2.6, 31, 2.6),
            (-7, 3, 30, 3),
            (8, 3.5, 28, 3),
            (15, 5.6, 25, 3.7),
            (20, 9.6, 17, 5.2),
            (25, 13.1, 10, 6.4),
            shaft(24),
            shaft(120),
        ],
        power=0.35,
    )
    slots = []
    for y, end in [(-14, 6), (0, 12), (14, 6)]:
        cutter = trimesh.creation.cylinder(radius=0.0028, height=0.035, sections=24)
        cutter.apply_translation([-0.024, y * 0.001, 0.004])
        tip = cutter.copy().apply_translation([(24 + end) * 0.001, 0, 0])
        slots.append(trimesh.util.concatenate([cutter, tip]).convex_hull)
    save("slotted_turner", trimesh.boolean.difference([blade, *slots], engine="manifold"))


def surfaces():
    beech_handle()
    skillet()
    slotted_turner()
    save(
        "wood",
        along_x(
            [
                (-61, 0, 8, 8),
                (-59, 0, 11, 10),
                (-53, 0, 12, 11),
                (-15, 0, 11, 11),
                (32, 0, 14, 12),
                (55, 0, 14, 12),
                (61, 0, 12, 10),
                (65, 0, 8, 6),
                (66, 0, 3, 2),
            ]
        ),
    )
    save("neck", arc(75, 11))
    save(
        "reader",
        along_x(
            [
                (-61, 111, 24, 14),
                (-57, 111, 29, 19),
                (-35, 112, 29, 20),
                (3, 113, 25, 19),
                (30, 112, 22, 17),
                (43, 110, 19, 13),
                (49, 110, 11, 8),
                (50, 110, 5, 3),
            ]
        ),
    )
    save(
        "rubber",
        along_x(
            [
                (-20, 9, 15, 6),
                (-16, 9, 17, 9),
                (-5, 9, 18, 9),
                (14, 10, 18, 9),
                (29, 12, 16, 8),
                (32, 12, 11, 4),
            ]
        ),
    )
    save(
        "bottle",
        trimesh.creation.revolve(
            np.array(
                [
                    (0, 0),
                    (27, 0),
                    (31, 2),
                    (32, 6),
                    (32, 18),
                    (31, 21),
                    (32, 24),
                    # Keep the upper groove clear of the label (64–122 mm).
                    (32, 124),
                    (31, 128),
                    (32, 132),
                    (32, 135),
                    (30, 142),
                    (26, 148),
                    (17, 155),
                    (14, 159),
                    (14, 171),
                    (0, 171),
                ]
            )
            * 0.001,
            sections=72,
        ),
    )
    bottle_label()


def cup_surface():
    """Use the same open 48-segment solid as Wuji Bench D04-2."""
    from wuji_bench.assets.generated_code.d04_2 import BOTTOM, HEIGHT, RADIUS, WALL
    from wuji_bench.assets.geometry import vessel

    save("d04_2_cup", vessel(RADIUS, HEIGHT, WALL, BOTTOM, segments=48).visual)


def fixture():
    root = ET.Element("mujoco", model="kitchen_tools")
    ET.SubElement(root, "compiler", angle="radian", meshdir="../meshes/kitchen")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "mesh", name="kitchen_neck", file="neck.stl")
    ET.SubElement(assets, "material", name="nickel", rgba=".62 .69 .74 1")
    world = ET.SubElement(root, "worldbody")

    def cylinder(name, x, z, r, h, rgba=None):
        style = {"material": "nickel"} if rgba is None else {"rgba": rgba}
        ET.SubElement(
            world, "geom", name=name, type="cylinder", size=f"{r} {h}", pos=f"{x} .045 {z}", **style
        )

    dark = ".11 .15 .19 1"
    cylinder("tap_foot", 0.095, 0.004, 0.037, 0.004)
    cylinder("tap_seal", 0.095, 0.009, 0.031, 0.001, dark)
    cylinder("tap_body", 0.095, 0.087, 0.023, 0.077)
    cylinder("tap_collar", 0.095, 0.164, 0.024, 0.004)
    cylinder("tap_pipe", 0.095, 0.206, 0.011, 0.038)
    ET.SubElement(
        world,
        "geom",
        type="mesh",
        mesh="kitchen_neck",
        pos=".02 .045 .244",
        material="nickel",
        contype="0",
        conaffinity="0",
    )

    # Separate short convex segments leave the entire interior clear.
    def point(a):
        return f"{0.02 + 0.075 * np.cos(a):.7f} .045 {0.244 + 0.075 * np.sin(a):.7f}"

    for i in range(18):
        ET.SubElement(
            world,
            "geom",
            name=f"bend{i}",
            type="capsule",
            size=".011",
            rgba="0 0 0 0",
            fromto=f"{point(i * np.pi / 18)} {point((i + 1) * np.pi / 18)}",
        )
    cylinder("aerator", -0.055, 0.232, 0.013, 0.012)
    cylinder("aerator_ring", -0.055, 0.222, 0.0132, 0.001, dark)
    cylinder("outlet", -0.055, 0.219, 0.010, 0.001, dark)
    ET.SubElement(
        world,
        "geom",
        name="valve_housing",
        type="cylinder",
        size=".017",
        material="nickel",
        fromto=".100 .045 .119 .145 .045 .119",
    )
    ET.SubElement(
        world,
        "geom",
        name="valve_stem",
        type="cylinder",
        size=".014",
        fromto=".145 .045 .119 .1635 .045 .119",
        material="nickel",
    )
    ET.SubElement(
        world,
        "geom",
        name="valve_seal",
        type="cylinder",
        size=".015",
        fromto=".146 .045 .119 .150 .045 .119",
        rgba=dark,
    )
    ET.indent(root)
    ET.ElementTree(root).write(ROOT / "mjcf/water_filling.xml", encoding="unicode")


def preview():
    # Preview the loose utensils without loading a robot or a rendering backend.
    from controller_bench.core.scene import build_object_element
    from controller_bench.core.taxonomy import TrackId
    from tracks.track5_functional.tasks.bottle_scanning import BottleScanningTask
    from tracks.track5_functional.tasks.pan_stirring import PanStirringTask
    from tracks.track5_functional.tasks.pot_transport import PotTransportTask

    root = ET.Element("mujoco", model="utensils")
    ET.SubElement(root, "compiler", angle="radian", meshdir="../meshes/kitchen")
    assets = ET.SubElement(root, "asset")
    # Retain the previous blade in the asset library for replaying saved scenes.
    if (OUT / "turner.stl").exists():
        ET.SubElement(assets, "mesh", name="legacy_turner", file="turner.stl")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", type="plane", size="1 1 .01")
    if (OUT / "d04_2_cup.stl").exists():
        ET.SubElement(assets, "mesh", name="cup_glass", file="d04_2_cup.stl")
        ET.SubElement(world, "geom", type="mesh", mesh="cup_glass", pos="0 .34 0", rgba=".37 .68 .78 .17")
    for task, y in ((PanStirringTask(), 0), (PotTransportTask(), -0.16), (BottleScanningTask(), 0.32)):
        for obj in task.build_episode(TrackId.TRACK5_FUNCTIONAL, seed=7).scene.objects:
            obj.initial_pose.pos[1] += y
            nodes, body = build_object_element(obj)
            for mesh in nodes:
                mesh.set("file", Path(mesh.get("file")).name)
                assets.append(mesh)
            world.append(body)
    ET.indent(root)
    ET.ElementTree(root).write(ROOT / "mjcf/kitchen_utensils.xml", encoding="unicode")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    surfaces()
    cup_surface()
    fixture()
    preview()
