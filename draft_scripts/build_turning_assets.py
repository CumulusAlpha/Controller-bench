"""Build millimetre-scale solids for the household tools. Only rebuilding needs manifold3d."""

import xml.etree.ElementTree as ET
from pathlib import Path

import manifold3d as cad
import numpy as np
import trimesh

from controller_bench.core.registry import REPO_ROOT
from controller_bench.core.scene import build_background_elements, build_object_element
from tracks.track4_language_atomic.turning import BIT_MM, make_scene

TOOLS = REPO_ROOT / "assets/tools"
MESH = TOOLS / "meshes/turning"
Solid = cad.Manifold
Section = cad.CrossSection


def save(name, solid):
    raw = solid.to_mesh()
    mesh = trimesh.Trimesh(
        raw.vert_properties[:, :3] * 0.001, raw.tri_verts, process=False
    )
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError(f"Invalid solid {name}")
    mesh.export(MESH / (name + ".stl"))


def lathe(profile):
    return Section([profile]).revolve(80)


def box(dims, center):
    return Solid.cube(dims, center=True).translate(center)


def thread(inner):
    # Both profiles share a right-hand 1.25 mm lead and a phase at z=0.
    # A thread flank is sampled on a cylinder, with a chamfer at each entry.
    start, end = (-22.5, -8.75) if inner else (-25, 0)
    n = 48
    z = np.linspace(start, end, round((end - start) / 1.25) * 16 + 1)[:, None]
    a = np.arange(n) / n
    phase = abs((z / 1.25 - a + 0.5) % 1 - 0.5)
    radius = 3.26 + np.clip((0.42 - phase) * 2.1, 0, 0.74)
    if inner:
        radius += 0.16 + np.maximum(0, 0.65 - np.minimum(z - start, end - z))
    else:
        radius = np.minimum(radius, 3 + z - start)
        radius = np.where(z > -0.8, 3.72, radius)
    angle = 2 * np.pi * a

    def ring(r, h):
        return np.stack(
            [r * np.cos(angle), r * np.sin(angle), h + np.zeros_like(angle)], axis=-1
        )

    rows = ring(radius, z)
    if inner:
        rows = np.concatenate(
            [
                rows,
                [
                    ring(7.6, end),
                    ring(8, end - 0.4),
                    ring(8, start + 0.4),
                    ring(7.6, start),
                ],
            ]
        )
    else:
        rows = np.concatenate(
            [
                rows,
                [
                    ring(6.9, 0),
                    ring(7.25, 0.35),
                    ring(7.25, 2.9),
                    ring(7.1, 3.32),
                    ring(6.6, 3.78),
                    ring(5.5, 4.13),
                    ring(3.6, 4.36),
                ],
            ]
        )
    faces = []
    verts = rows.reshape(-1, 3).tolist()
    for i in range(len(rows) if inner else len(rows) - 1):
        for j in range(n):
            lo = i * n + j
            hi = i * n + (j + 1) % n
            nxt = (lo + n) % len(verts)
            adj = (hi + n) % len(verts)
            faces.extend([(lo, hi, nxt), (hi, adj, nxt)])
    if inner:
        faces = [f[::-1] for f in faces]
    else:
        for i in range(1, n - 1):
            faces.extend(
                [
                    (0, i + 1, i),
                    (len(verts) - n, len(verts) - n + i, len(verts) - n + i + 1),
                ]
            )
    solid = Solid(cad.Mesh(np.float32(verts), np.uint32(faces)))
    if not inner:
        solid -= box((17, 1.95, 4), (0, 0, 4.15))
    return solid


def hardware():
    save(
        "block",
        Section.square((168, 108), center=True).offset(3, quality=48).extrude(32.5)
        - Solid.cylinder(30, 8.65, quality=80).translate((0, 0, 6)),
    )
    save("m8_pan", thread(False))
    save("m8_insert", thread(True))


def house_key():
    # The tip is the origin. Outline in XZ, stock thickness along Y.
    teeth = [
        (3.6, 0),
        (4, 2.3),
        (2.0, 4.1),
        (2, 4.9),
        (4, 6.6),
        (4, 7.4),
        (2.7, 8.8),
        (2.7, 9.5),
        (4, 10.8),
        (4, 12.1),
        (1.4, 14.3),
        (1.4, 15.2),
        (3.45, 17),
        (3.45, 18.2),
        (2.1, 19.6),
        (2.1, 20.3),
        (4, 22),
        (4, 25.7),
        (5.2, 25.7),
        (5.2, 29),
        (-5.2, 29),
        (-5.2, 25.7),
        (-4, 25.7),
        (-4, 1.9),
        (-2.5, 0),
    ]
    bow = Section(
        [
            [
                (-5, 28),
                (5, 28),
                (12, 35),
                (12, 44),
                (6, 51),
                (-6, 51),
                (-12, 44),
                (-12, 35),
            ]
        ]
    )
    bow = bow.offset(-2).offset(2, quality=48)
    key = (bow + Section([teeth])).offset(-0.17).offset(0.17, quality=20)
    hole = (
        Section.square((6, 0.5), center=True).offset(2, quality=48).translate((0, 46))
    )

    def plate(profile, thick):
        return profile.extrude(thick).translate((0, 0, -thick / 2)).rotate((90, 0, 0))

    metal = plate(key - hole, 2.2)
    # Recessed bow panel, raised rim around the ring slot and milled blade grooves.
    stamp = plate(bow.offset(-1.25) - hole.offset(0.85), 0.5)
    for sign in (-1, 1):
        metal -= stamp.translate((0, sign * 1.21, 0))
        for x, w in [(-2.15, 1.1), (0.1, 0.65)]:
            metal -= box((w, 0.8, 28), (x * sign, 1.13 * sign, 12))
        for i in range(-2, 3):
            metal -= box((0.62, 0.42, 6), (i * 1.9, sign * 1.08, 37))
    save("house_key", metal)
    # Keyway through a solid brass plug, with a blind backstop at the origin.
    plug = lathe([(0, -2), (7.2, -2), (7.2, 23.6), (6.8, 24), (0, 24)])
    save("plug", plug - box((9.0, 2.85, 26), (0, 0, 13)))
    bore = Solid.cylinder(40, 7.55, quality=64).rotate((90, 0, 0)).translate((0, 10, 0))
    save("door", box((230, 38, 158), (0, 8, 0)) - bore)
    save(
        "rose",
        lathe(
            [
                (7.5, 0),
                (29, 0),
                (29, 1.5),
                (28.6, 2.4),
                (27, 3.6),
                (23, 4),
                (18, 4.4),
                (16.5, 5.3),
                (15, 7),
                (15, 10),
                (14.6, 11),
                (13, 12),
                (12.9, 12.6),
                (12, 13),
                (7.5, 13),
            ]
        ),
    )


def slotted_blade():
    """Loft the parallel flats into the round shank as one forged steel part."""
    width, thickness, flat = BIT_MM
    # Spread vertices across the two faces as well as the rounded corners.
    # Each quadrant ends just before the next one to keep the seam watertight.
    w, h = width / 2, thickness / 2

    def perimeter(inset):
        r = 0.2
        a = np.linspace(0, np.pi / 2, 7)
        corner = [w - r, h - r] + (r - inset) * np.column_stack((np.cos(a), np.sin(a)))
        side = np.linspace([w - inset, 0], corner[0], 4, endpoint=False)
        face = np.linspace(corner[-1], [0, h - inset], 11)
        quadrant = np.vstack([side, corner[:-1], face])
        upper = np.vstack([quadrant[:-1], quadrant[:0:-1] * [-1, 1]])
        return np.vstack([upper, -upper])

    edge = perimeter(0)
    theta = np.linspace(0, 2 * np.pi, len(edge), endpoint=False)
    shank = 3 * np.column_stack((np.cos(theta), np.sin(theta)))
    sections = [(0, perimeter(0.1)), (0.1, edge), (flat, edge)]
    for t in np.linspace(0, 1, 33)[1:]:
        blend = t * t * (3 - 2 * t)
        sections.append((flat + 13 * t, edge + (shank - edge) * blend))
    sections.append((79, shank))

    n = len(edge)
    vertices = [(x, y, z) for z, section in sections for x, y in section]
    faces = []
    for row in range(len(sections) - 1):
        for i in range(n):
            a = row * n + i
            b = row * n + (i + 1) % n
            faces.extend([(a, b, a + n), (b, b + n, a + n)])
    top = len(vertices) - n
    for i in range(1, n - 1):
        faces.extend([(0, i + 1, i), (top, top + i, top + i + 1)])
    return Solid(cad.Mesh(np.float32(vertices), np.uint32(faces)))


def screwdriver():
    # Contoured, fluted two-component handle and recessed rubber ribs.
    handle = lathe(
        [
            (0, 0),
            (10.5, 0),
            (12, 1),
            (12, 5),
            (10.5, 7),
            (9, 11),
            (9, 15),
            (11, 22),
            (13.3, 33),
            (14.5, 48),
            (14.5, 60),
            (13.7, 72),
            (12, 81),
            (10, 85),
            (7, 87),
            (0, 88),
        ]
    )
    strips = []
    for i in range(6):
        cutter = (
            Solid.cylinder(64, 4, quality=32)
            .translate((15.4, 0, 19))
            .rotate((0, 0, 60 * i))
        )
        strips.append(handle ^ cutter)
        handle -= cutter
    save("driver_grip", handle)
    save("inlay", strips[0])
    save(
        "driver_neck",
        lathe([(0, 0), (3, 0), (3.5, 2), (3.5, 5), (5, 6), (5, 9), (0, 9)]),
    )
    save("blade", slotted_blade())


def preview(key):
    scene = make_scene(key, 0)
    root = ET.Element("mujoco", model="key_unlocking" if key else "screw_driving")
    ET.SubElement(root, "compiler", angle="radian", meshdir="../meshes/turning")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    materials, props = build_background_elements(scene.background)
    assets.extend(materials)
    world.extend(props)
    for obj in scene.objects:
        meshes, body = build_object_element(obj)
        assets.extend(meshes)
        world.append(body)
    from controller_bench.core.scene import add_screw_constraints

    add_screw_constraints(root, scene.objects)
    for node in assets.findall("mesh"):
        node.set("file", Path(node.get("file")).name)
    for node in assets.findall("texture"):
        node.set("file", "../textures/" + Path(node.get("file")).name)
    ET.indent(root)
    ET.ElementTree(root).write(TOOLS / "mjcf" / (root.get("model") + ".xml"))


if __name__ == "__main__":
    MESH.mkdir(exist_ok=True)
    hardware()
    house_key()
    screwdriver()
    for key in (False, True):
        preview(key)
