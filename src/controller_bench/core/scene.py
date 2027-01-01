"""Dynamic MJCF scene composer for UniLab[Motrix] (supports robot, objects, and reserved backgrounds)."""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .registry import REPO_ROOT, load_robot_config
from .types import BackgroundSpec, BimanualConfig, ObjectSpec, Pose6D, RobotConfig, SceneSpec


def resolve_robot_mjcf(robot: RobotConfig) -> Path | None:
    """Resolve the first existing MJCF file from a robot config."""
    if robot.bimanual:
        return resolve_robot_mjcf(robot.bimanual.left)
    for candidate in robot.mjcf_candidates:
        p = Path(candidate)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.exists():
            return p.resolve()
    return None


def _fmt_vec(vals: list[float]) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def _build_fallback_hand_elements(
    robot: RobotConfig,
    hand_pose: Pose6D,
) -> tuple[list[ET.Element], ET.Element, list[ET.Element]]:
    """Fallback parametric 5-finger dexterous hand when external robot meshes are unavailable."""
    palm = ET.Element(
        "body",
        name=robot.base_body,
        pos=_fmt_vec(hand_pose.pos),
        quat=_fmt_vec(hand_pose.quat_wxyz),
    )
    ET.SubElement(
        palm,
        "geom",
        name=f"{robot.base_body}_geom",
        type="box",
        size="0.042 0.045 0.012",
        mass="0.18",
        rgba="0.65 0.78 0.88 1.0",
        friction="0.9 0.005 0.0001",
    )

    joint_names = robot.joint_names or [f"joint_{i}" for i in range(robot.num_actuated_joints)]
    num_fingers = max(1, min(5, len(joint_names) // 4 or 1))
    joints_per_finger = max(1, len(joint_names) // num_fingers)
    tip_names = list(robot.fingertip_bodies.values())

    actuators: list[ET.Element] = []
    j_idx = 0
    for f_idx in range(num_fingers):
        x_off = -0.032 + 0.016 * f_idx
        y_off = 0.042 if f_idx > 0 else -0.01
        parent = palm
        for seg in range(joints_per_finger):
            if j_idx >= len(joint_names):
                break
            j_name = joint_names[j_idx]
            is_tip = seg == joints_per_finger - 1
            body_name = (
                tip_names[f_idx]
                if (is_tip and f_idx < len(tip_names))
                else f"finger{f_idx + 1}_link{seg + 1}"
            )
            pos = [x_off, y_off, 0.014] if seg == 0 else [0.0, 0.0, 0.028]
            link = ET.SubElement(parent, "body", name=body_name, pos=_fmt_vec(pos))
            ET.SubElement(
                link,
                "joint",
                name=j_name,
                type="hinge",
                axis="1 0 0" if seg % 2 == 0 else "0 1 0",
                range="-0.45 1.55",
                armature="0.0005",
                damping="0.02",
            )
            ET.SubElement(
                link,
                "geom",
                name=f"{body_name}_geom",
                type="capsule",
                fromto="0 0 0 0 0 0.026",
                size="0.0075",
                mass="0.015",
                rgba="0.82 0.78 0.72 1.0",
                friction="0.9 0.005 0.0001",
            )
            act = ET.Element(
                "position",
                name=f"{j_name}_actuator",
                joint=j_name,
                kp="0.5",
                kv="0.03",
                ctrlrange="-0.45 1.55",
            )
            actuators.append(act)
            parent = link
            j_idx += 1

    return [], palm, actuators


def resolve_wuji2_right() -> Path:
    """Use the bundled Wuji 2.2 right hand unless a vendor hand2_2 root is specified."""
    return _wuji_model("right", "assets/robots/mjcf/hand/wuji2/right.xml")


def _wuji_model(side: str, bundled: str) -> Path:
    configured = os.environ.get("WUJI2_MODEL_DIR")
    if configured:
        path = Path(configured).expanduser() / f"body/mjcf/{side}.xml"
    else:
        path = REPO_ROOT / bundled
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set WUJI2_MODEL_DIR to a hand2_2 directory")
    return path.resolve()


def _inline_hand_attachment(root: ET.Element, model_dir: Path, robot: RobotConfig) -> None:
    """Expose a mounted hand to UniSim's XML joint inventory while preserving its frames."""
    asset = root.find("asset")
    if robot.mount is not None:
        mount = root.find(f".//body[@name='{robot.flange_body}']")
        if mount is None:
            raise ValueError(f"Missing terminal link {robot.flange_body}")
        hand_path = (
            _wuji_model(robot.default_side, robot.hand_mjcf)
            if robot.hand_id == "wuji2" else REPO_ROOT / robot.hand_mjcf
        )
        hand_root = robot.hand_root
        prefix = f"{robot.hand_id}:"
    else:
        # Legacy standalone models may already declare an MJCF attachment.
        mount = root.find(".//attach/..")
        if mount is None:
            return
        attach = mount.find("attach")
        model = asset.find(f"model[@name='{attach.attrib['model']}']")
        if model is None or not model.get("file") or len(root.findall(".//attach")) != 1:
            raise ValueError("Expected one named MJCF hand attachment")
        hand_path = (model_dir / model.attrib["file"]).resolve()
        hand_root = attach.attrib["body"]
        prefix = attach.get("prefix", "")
        asset.remove(model)
        mount.remove(attach)
    hand = ET.parse(hand_path).getroot()
    palm = hand.find(f"worldbody/body[@name='{hand_root}']")
    if palm is None:
        raise ValueError(f"Missing hand root in {hand_path}")
    if robot.mount is not None:
        if hand.get("model") != robot.mounted_hand_model:
            raise ValueError(f"Expected {robot.mounted_hand_model} at {hand_path}")
        palm.set("pos", " ".join(map(str, robot.mount.pos)))
        palm.set("quat", " ".join(map(str, robot.mount.quat_wxyz)))
        for geom in palm.iter("geom"):
            if geom.get("group") == "2":
                geom.set("rgba", "0 0 0 0")
                geom.set("friction", "0.95 0.008 0.0002")
                geom.set("solref", "0.004 1")
                geom.set("solimp", "0.95 0.99 0.001")
        for material in hand.findall("asset/material"):
            # Motrix ignores the MuJoCo specular/shininess attributes.
            for key in ("specular", "shininess"):
                material.attrib.pop(key, None)
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for exclude in hand.findall("contact/exclude"):
            ET.SubElement(
                contact,
                "exclude",
                body1=prefix + exclude.attrib["body1"],
                body2=prefix + exclude.attrib["body2"],
            )
    # Hand assets and joint references share the attachment namespace.
    for node in hand.iter():
        for key in ("name", "mesh", "joint", "material", "class", "childclass"):
            if key in node.attrib:
                node.set(key, prefix + node.attrib[key])
    compiler = hand.find("compiler")
    mesh_dir = hand_path.parent / (compiler.get("meshdir", "") if compiler is not None else "")
    if robot.mounted_hand_model and not mesh_dir.is_dir():
        # Wuji Bench source trees store the vendor mesh bundle separately.
        bundle = next((a for a in hand_path.parents if a.name == "assets"), None)
        if bundle is not None:
            mesh_dir = bundle / "meshes/robots/wuji2" / robot.default_side
    for child in hand.findall("asset/*"):
        if child.tag == "mesh" and "file" in child.attrib:
            child.set("file", str((mesh_dir / child.attrib["file"]).resolve()))
        asset.append(child)
    # Keep the hand defaults scoped to the hand instead of inheriting UR5e joint defaults.
    defaults = hand.find("default")
    if defaults is not None:
        defaults.set("class", prefix + "hand_defaults")
        palm.set("childclass", defaults.attrib["class"])
        parent = root.find("default")
        if parent is None:
            parent = ET.SubElement(root, "default")
        parent.append(defaults)
    mount.append(palm)
    actuators = root.find("actuator")
    if actuators is None:
        raise ValueError("Arm model must declare its actuators")
    actuators.extend(hand.findall("actuator/*"))


def _place_on_table(base: ET.Element, robot: RobotConfig, scene: SceneSpec) -> None:
    """Translate the fixed base using FK of the configured home, including the hand mount."""
    xy = scene.arm_home_xy or robot.home_xy
    if xy is None or not np.isfinite(xy).all():
        raise ValueError("Expected a finite wrist XY target")
    eef = base.find(f".//body[@name='{robot.eef_body}']")
    if eef is None:
        raise ValueError(f"Missing wrist {robot.eef_body}")
    parents = {child: body for body in base.iter("body") for child in body.findall("body")}
    chain = []
    while eef is not base:
        chain.append(eef)
        eef = parents[eef]

    home = dict(zip(robot.arm_joint_names, robot.default_qpos[:len(robot.arm_joint_names)], strict=True))
    yaw = Rotation.from_euler("z", robot.base_yaw_rad)
    rot, offset = yaw, np.zeros(3)
    for body in reversed(chain):
        if any(key in body.attrib for key in ("euler", "axisangle", "xyaxes", "zaxis")):
            raise ValueError("Arm FK requires body orientation in WXYZ quaternion form")
        offset += rot.apply(np.fromstring(body.get("pos", "0 0 0"), sep=" "))
        quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
        rot = rot * Rotation.from_quat(np.roll(quat, -1))
        for joint in body.findall("joint"):
            if joint.get("type", "hinge") != "hinge" or "axis" not in joint.attrib:
                raise ValueError("Arm FK requires hinge joints with explicit local axes")
            axis = np.fromstring(joint.attrib["axis"], sep=" ")
            if joint.get("name") not in home or np.linalg.norm(axis) < 1e-8:
                raise ValueError(f"Invalid joint in arm FK chain: {joint.attrib}")
            angle = home.pop(joint.attrib["name"]) - float(joint.get("ref", 0))
            turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle)
            pivot = np.fromstring(joint.get("pos", "0 0 0"), sep=" ")
            offset += rot.apply(pivot - turn.apply(pivot))
            rot = rot * turn
    if home:
        raise ValueError(f"Arm joints missing from wrist chain: {list(home)}")
    origin = np.asarray(xy) - offset[:2]
    table = scene.background
    if table.preset in ("workbench", "tabletop", "home") and np.any(
        abs(origin - table.table_center_xy) + robot.base_radius_m > np.asarray(table.table_size_xy) / 2
    ):
        raise ValueError("Hand target would place the arm base outside the workbench")
    base.set("pos", _fmt_vec([*origin, table.table_height]))
    base.set("quat", _fmt_vec(np.roll(yaw.as_quat(), 1)))


def _bimanual_elements(
    rig: BimanualConfig, base: ET.Element, contacts: ET.Element,
) -> tuple[list[ET.Element], ET.Element, list[ET.Element], list[ET.Element]]:
    assets, actuators = [], []
    defaults = ET.Element("default")
    for side, chain in (("left", rig.left), ("right", rig.right)):
        exclusions = ET.Element("contact")
        meshes, arm, drives, classes = _load_robot_elements(chain, None, contacts=exclusions)
        arm.set("pos", _fmt_vec([*rig.base_xy(side), 0]))
        yaw = Rotation.from_euler("z", chain.base_yaw_rad)
        arm.set("quat", _fmt_vec(np.roll(yaw.as_quat(), 1)))
        for body in arm.iter("body"):
            body.set("gravcomp", "1")

        # MJCF derives unnamed mesh IDs from filenames. Make them explicit before
        # qualifying both declarations and references with the chain's namespace.
        for asset in meshes:
            if asset.tag == "mesh" and "name" not in asset.attrib:
                asset.set("name", Path(asset.attrib["file"]).stem)
        for element in [arm, exclusions, *meshes, *drives, *classes]:
            for node in element.iter():
                for key in ("name", "mesh", "material", "class", "childclass", "joint", "body1", "body2"):
                    if key in node.attrib:
                        node.set(key, f"{side}_{node.attrib[key]}")
        assets.extend(meshes)
        actuators.extend(drives)
        contacts.extend(exclusions)
        base.append(arm)
        for group in classes:
            defaults.extend(group)
    return assets, base, actuators, [defaults]


def _load_robot_elements(
    robot: RobotConfig,
    hand_pose: Pose6D | None,
    base_pose: Pose6D | None = None,
    *,
    contacts: ET.Element,
) -> tuple[list[ET.Element], ET.Element, list[ET.Element], list[ET.Element]]:
    """Extract assets, root body, defaults, and actuators from a real robot MJCF (e.g. Wuji Hand 2)."""
    if robot.bimanual:
        pose = base_pose or hand_pose
        base = ET.Element("body", name=robot.base_body, pos=_fmt_vec(pose.pos), quat=_fmt_vec(pose.quat_wxyz))
        return _bimanual_elements(robot.bimanual, base, contacts)

    mjcf_path = resolve_robot_mjcf(robot)
    if mjcf_path is None:
        if robot.floating_wrist:
            raise FileNotFoundError(f"Floating hand MJCF missing for {robot.robot_id}")
        if robot.arm_joint_names:
            raise FileNotFoundError(f"Arm MJCF missing for {robot.robot_id}: {robot.mjcf_candidates}")
        assets, palm, acts = _build_fallback_hand_elements(robot, hand_pose)
        return assets, palm, acts, []

    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    if robot.arm_joint_names:
        _inline_hand_attachment(root, mjcf_path.parent, robot)
        if robot.mounted_hand_model:
            contacts.extend(root.findall("contact/exclude"))
    compiler = root.find("compiler")
    meshdir = Path(compiler.get("meshdir", "")) if compiler is not None else Path("")
    mesh_base = (mjcf_path.parent / meshdir).resolve()

    assets: list[ET.Element] = []
    asset_el = root.find("asset")
    if asset_el is not None:
        for child in list(asset_el):
            c = copy.deepcopy(child)
            if c.tag == "mesh":
                c.attrib.pop("content_type", None)
                file_attr = c.get("file")
                if file_attr:
                    c.set("file", str((mesh_base / file_attr).resolve()))
            assets.append(c)

    defaults: list[ET.Element] = []
    for d in root.findall("default"):
        defaults.append(copy.deepcopy(d))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"Robot MJCF missing <worldbody>: {mjcf_path}")

    palm_body = None
    for b in worldbody.findall("body"):
        if b.get("name") == robot.base_body:
            palm_body = copy.deepcopy(b)
            break
    if palm_body is None:
        if robot.arm_joint_names:
            raise ValueError(f"Missing arm base {robot.base_body!r} in {mjcf_path}")
        bodies = worldbody.findall("body")
        if not bodies:
            raise ValueError(f"Robot MJCF has no bodies: {mjcf_path}")
        palm_body = copy.deepcopy(bodies[0])

    if not robot.arm_joint_names and root.find("contact") is not None:
        # A standalone hand can be extracted from a larger source model.
        bodies = {body.get("name") for body in palm_body.iter("body")}
        for exclude in root.findall("contact/exclude"):
            if exclude.get("body1") in bodies and exclude.get("body2") in bodies:
                contacts.append(exclude)

    # Remove any embedded freejoint on the palm for fixed-palm / servo-mounted atomic bench,
    # and position palm at the episode initial_hand_pose.
    for fj in list(palm_body.findall("freejoint")):
        palm_body.remove(fj)
    # A mounted palm follows the chain. Preserve the MJCF root pose unless overridden.
    root_pose = base_pose if robot.arm_joint_names else hand_pose
    if root_pose is not None:
        palm_body.set("pos", _fmt_vec(root_pose.pos))
        palm_body.set("quat", _fmt_vec(root_pose.quat_wxyz))

    actuators: list[ET.Element] = []
    act_el = root.find("actuator")
    if robot.floating_wrist:
        # Servo targets are displacements in the initial mount frame, followed
        # by intrinsic XYZ rotations. The fingers retain their vendor drives.
        for asset in assets:
            if asset.tag == "material":
                asset.attrib.pop("specular", None)
                asset.attrib.pop("shininess", None)
        for body in palm_body.iter("body"):
            body.set("gravcomp", "1")
        for geom in palm_body.iter("geom"):
            if geom.get("group") == "2":
                geom.set("rgba", "0 0 0 0")
                geom.set("solref", "0.004 1")
        for i, name in enumerate(robot.joint_names[:6]):
            slide = i < 3
            axis = ("1 0 0", "0 1 0", "0 0 1")[i % 3]
            limits = "-0.5 0.5" if slide else "-6.28 6.28"
            ET.SubElement(palm_body, "joint", name=name, type="slide" if slide else "hinge",
                          axis=axis, range=limits, armature="0.2" if slide else "0.01")
            actuators.append(ET.Element("position",
                          name=name, joint=name, ctrlrange=limits,
                          kp="6000" if slide else "100", kv="130" if slide else "2.5"))
    if act_el is not None:
        for a in list(act_el):
            actuators.append(copy.deepcopy(a))

    return assets, palm_body, actuators, defaults


WORKBENCH_HEIGHT_M = 0.824


def _workbench_frame(bg: BackgroundSpec) -> list[ET.Element]:
    """Four corner posts, adjustable feet and a low shelf, based on the DexBioLab tables."""
    cx, cy = bg.table_center_xy
    hx, hy = (length / 2 for length in bg.table_size_xy)
    if min(hx, hy) <= 0.10:
        raise ValueError("A workbench needs more than 0.20 m on each side for its feet")
    floor = bg.table_height - WORKBENCH_HEIGHT_M
    blue = "0.14 0.30 0.52 1"
    black = "0.06 0.07 0.10 1"
    frame = []

    def add(name, shape, x, y, bottom, top, half_size, color):
        frame.append(
            ET.Element(
                "geom",
                name=f"bench_{name}",
                type=shape,
                pos=_fmt_vec([x, y, (bottom + top) / 2]),
                size=_fmt_vec([*half_size, (top - bottom) / 2]),
                rgba=color,
            )
        )

    # Heights are shared at the seams so the feet, posts and apron meet exactly.
    apron = bg.table_height - 0.065
    add("apron", "box", cx, cy, apron, bg.table_height - 0.04, [hx, hy], blue)
    for ix, dx in enumerate((-1, 1)):
        for iy, dy in enumerate((-1, 1)):
            x, y = cx + dx * (hx - 0.055), cy + dy * (hy - 0.055)
            corner = f"{ix}{iy}"
            add(f"foot_{corner}", "cylinder", x, y, floor, floor + 0.02, [0.04], black)
            add(f"stem_{corner}", "cylinder", x, y, floor + 0.02, floor + 0.05, [0.012], black)
            add(f"leg_{corner}", "box", x, y, floor + 0.05, apron, [0.023, 0.023], blue)
    add("shelf_frame", "box", cx, cy, floor + 0.11, floor + 0.14, [hx - 0.078, hy - 0.032], blue)
    add("shelf", "box", cx, cy, floor + 0.14, floor + 0.15, [hx - 0.078, hy - 0.032], "0.43 0.46 0.50 1")
    return frame


def _wooden_frame(bg: BackgroundSpec) -> list[ET.Element]:
    cx, cy = bg.table_center_xy
    hx, hy = (length / 2 - 0.075 for length in bg.table_size_xy)
    if min(hx, hy) <= 0.037:
        raise ValueError("Wooden table too small for its four legs")
    height = WORKBENCH_HEIGHT_M - 0.04
    frame = []
    for i, dx in enumerate((-hx, hx)):
        for j, dy in enumerate((-hy, hy)):
            frame.append(
                ET.Element(
                    "geom",
                    name=f"bench_leg_{i}{j}",
                    type="box",
                    rgba="0.38 0.205 0.105 1",
                    size=_fmt_vec([0.037, 0.037, height / 2]),
                    pos=_fmt_vec([cx + dx, cy + dy, bg.table_height - 0.04 - height / 2]),
                )
            )
        for side, x, y, a, b in (("x", dx, 0, 0.013, hy), ("y", 0, (-hy, hy)[i], hx, 0.013)):
            frame.append(
                ET.Element(
                    "geom",
                    name=f"bench_rail_{side}{i}",
                    type="box",
                    rgba="0.43 0.23 0.115 1",
                    size=_fmt_vec([a, b, 0.04]),
                    pos=_fmt_vec([cx + x, cy + y, bg.table_height - 0.08]),
                )
            )
    return frame


def _background_xml(path: Path, assets: list[ET.Element], world: list[ET.Element]) -> None:
    """Resolve file references before moving asset elements into the temporary scene."""
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    for node in root.findall("asset/*"):
        if node.tag in ("mesh", "texture") and node.get("file"):
            key = "meshdir" if node.tag == "mesh" else "texturedir"
            directory = compiler.get(key, "") if compiler is not None else ""
            node.set("file", str((path.parent / directory / node.attrib["file"]).resolve(strict=True)))
        assets.append(node)
    world.extend(root.findall("worldbody/*"))


def build_background_elements(bg: BackgroundSpec) -> tuple[list[ET.Element], list[ET.Element]]:
    """Build MJCF background assets and worldbody elements.

    Tracks 1-3 use `empty` or `tabletop`.
    Tracks 4-6 can supply `bg.mjcf_path`, `bg.static_props`, `bg.articulated_fixtures`,
    `bg.distractors`, and `bg.cameras` without changing the core scene composer.
    """
    assets: list[ET.Element] = []
    world_elems: list[ET.Element] = []

    # Keep legacy scenes at their original floor height.
    workbench = bg.preset == "workbench"
    home = bg.preset == "home"
    floor_pos = _fmt_vec([0, 0, bg.table_height - WORKBENCH_HEIGHT_M]) if workbench or home else "0 0 -0.05"
    world_elems.append(
        ET.Element(
            "geom",
            name="bench_floor",
            type="plane",
            pos=floor_pos,
            size="3.0 3.0 0.05",
            rgba="0.92 0.93 0.95 1.0",
            friction="0.8 0.005 0.0001",
        )
    )

    if bg.preset in {"tabletop", "workbench", "kitchen", "lab", "home"}:
        hx = bg.table_size_xy[0] * 0.5
        hy = bg.table_size_xy[1] * 0.5
        hz = 0.02
        tz = bg.table_height - hz
        world_elems.append(
            ET.Element(
                "geom",
                name="bench_table",
                type="box",
                pos=_fmt_vec([bg.table_center_xy[0], bg.table_center_xy[1], tz]),
                size=_fmt_vec([hx, hy, hz]),
                **({"material": "walnut"} if home else {
                    "rgba": "0.49 0.51 0.53 1" if workbench else "0.76 0.68 0.58 1.0"
                }),
                friction="0.85 0.005 0.0001",
            )
        )

    if home:
        world_elems.extend(_wooden_frame(bg))
        # Move only the room. The table, arm, and task fixtures share workspace coordinates.
        room: list[ET.Element] = []
        _background_xml(REPO_ROOT / "assets/tools/mjcf/kitchen.xml", assets, room)
        if bg.kitchen_offset_y_m:
            for node in room:
                pos = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
                pos[1] += bg.kitchen_offset_y_m
                node.set("pos", _fmt_vec(pos))
        world_elems.extend(room)
    if workbench:
        world_elems.extend(_workbench_frame(bg))

    if bg.enable_support_pedestal:
        ped = ET.Element(
            "body",
            name="support_pedestal",
            pos=_fmt_vec([0.0, 0.0, bg.pedestal_height * 0.5]),
        )
        ET.SubElement(
            ped,
            "geom",
            name="support_pedestal_geom",
            type="cylinder",
            size=_fmt_vec([0.05, bg.pedestal_height * 0.5]),
            rgba="0.55 0.58 0.62 0.8",
            friction="0.8 0.005 0.0001",
        )
        world_elems.append(ped)

    if bg.mjcf_path:
        path = Path(bg.mjcf_path)
        if not path.is_absolute() and (REPO_ROOT / path).exists():
            path = REPO_ROOT / path
        _background_xml(path, assets, world_elems)

    # Reserved hook: declarative static props & distractors
    for idx, prop in enumerate(bg.static_props + bg.distractors):
        geom_type = str(prop.get("geometry_type", "box"))
        pos = prop.get("pos", [0.25, 0.25, bg.table_height + 0.03])
        size = prop.get("size", [0.03, 0.03, 0.03])
        rgba = prop.get("rgba", [0.45, 0.55, 0.65, 1.0])
        name = str(prop.get("name", f"bg_prop_{idx}"))
        world_elems.append(
            ET.Element(
                "geom",
                name=name,
                type=geom_type,
                pos=_fmt_vec(pos),
                size=_fmt_vec(size),
                rgba=_fmt_vec(rgba),
                **({"contype":"0","conaffinity":"0"} if prop.get("visual_only") else {}),
            )
        )

    # Reserved hook: scene cameras (Vision-based S0 & Tracks 4-6)
    for cam in bg.cameras:
        world_elems.append(
            ET.Element(
                "camera",
                name=cam.name,
                pos=_fmt_vec(cam.pos),
                quat=_fmt_vec(cam.quat_wxyz),
                fovy=f"{cam.fovy:.2f}",
            )
        )

    return assets, world_elems


def build_object_element(obj: ObjectSpec) -> tuple[list[ET.Element], ET.Element]:
    """Build a free, hinged or vertically guided body, optionally with compound geometry."""
    assets: list[ET.Element] = []
    body = ET.Element(
        "body",
        name=obj.name,
        pos=_fmt_vec(obj.initial_pose.pos),
        quat=_fmt_vec(obj.initial_pose.quat_wxyz),
    )
    if hinge := obj.hinge:
        if obj.vertical_slide:
            raise ValueError("A hinged object cannot have a vertical guide")
        if hinge.lead_m_per_turn:
            ET.SubElement(body, "joint", name=f"{obj.name}_advance", type="slide",
                          axis=_fmt_vec(hinge.axis))
        ET.SubElement(
            body,
            "joint",
            name=f"{obj.name}_hinge",
            type="hinge",
            axis=_fmt_vec(hinge.axis),
            limited="true",
            solreflimit="0.004 1",
            range=f"0 {hinge.travel_rad}",
            damping=str(hinge.damping),
            frictionloss=str(hinge.friction_nm),
        )
    elif guide := obj.vertical_slide:
        # Counterbalance guided fixtures to avoid creep from soft dry friction at rest.
        body.set("gravcomp", "1")
        if obj.initial_pose.quat_wxyz != [1, 0, 0, 0]:
            raise ValueError("Vertical guides require an unrotated body frame")
        ET.SubElement(
            body,
            "joint",
            name=f"{obj.name}_slide",
            type="slide",
            axis="0 0 -1",
            limited="true",
            solreflimit="0.004 1",
            range=f"0 {guide.travel_m}",
            damping=str(guide.damping),
            frictionloss=str(guide.friction_n),
        )
    else:
        ET.SubElement(body, "freejoint", name=f"{obj.name}_freejoint")

    if obj.parts:
        if abs(sum(part.mass_fraction for part in obj.parts) - 1) > 1e-6:
            raise ValueError("Object mass fractions must sum to one")
        for part in obj.parts:
            name = f"{obj.name}_{part.name}"
            geom = ET.SubElement(
                body,
                "geom",
                name=name,
                type=part.shape,
                pos=_fmt_vec(part.pose.pos),
                quat=_fmt_vec(part.pose.quat_wxyz),
                mass=str(part.mass_fraction * obj.mass),
                rgba=_fmt_vec(part.rgba),
                contype=str(part.contype),
                conaffinity=str(part.conaffinity),
                friction=_fmt_vec(obj.friction),
            )
            if part.contact_time_s is not None:
                # Avoid tunnelling through thin features during tool impacts.
                geom.set("solref", f"{part.contact_time_s} 1")
                geom.set("priority", "1")
            if part.shape in ("mesh", "sdf"):
                if not part.mesh_path:
                    raise ValueError(f"Missing mesh path for {name}")
                path = REPO_ROOT / part.mesh_path
                # Saved hammer episodes may predate the category rename or meshes/ split.
                legacy_tools = REPO_ROOT / "assets/tools_and_scenes"
                if path.parent in (legacy_tools / "hammer_nail", legacy_tools / "meshes/hammer_nail"):
                    if not path.exists():
                        path = REPO_ROOT / "assets/tools/meshes/hammer_nail" / path.name
                path = path.resolve(strict=True)
                assets.append(ET.Element("mesh", name=name, file=str(path)))
                geom.set("mesh", name)
            else:
                geom.set("size", _fmt_vec(part.size))
        return assets, body

    geom_type = obj.geometry_type
    size = obj.size
    if geom_type == "mesh" and obj.mesh_path and Path(obj.mesh_path).exists() and obj.mesh_path.lower().endswith(".stl"):
        mesh_name = f"{obj.name}_mesh"
        assets.append(ET.Element("mesh", name=mesh_name, file=str(Path(obj.mesh_path).resolve())))
        ET.SubElement(
            body,
            "geom",
            name=f"{obj.name}_geom",
            type="mesh",
            mesh=mesh_name,
            mass=f"{obj.mass:.6f}",
            friction=_fmt_vec(obj.friction),
            rgba=_fmt_vec(obj.rgba),
        )
    else:
        # Use analytic primitive (box / cylinder / sphere / capsule) for fast, exact MotrixSim contact
        prim_type = geom_type if geom_type in {"box", "cylinder", "sphere", "capsule"} else "box"
        if prim_type == "box" and len(size) < 3:
            size = [size[0], size[0], size[0]]
        elif prim_type in {"cylinder", "capsule"} and len(size) < 2:
            size = [size[0], size[0]]
        elif prim_type == "sphere":
            size = [size[0]]
        ET.SubElement(
            body,
            "geom",
            name=f"{obj.name}_geom",
            type=prim_type,
            size=_fmt_vec(size),
            mass=f"{obj.mass:.6f}",
            friction=_fmt_vec(obj.friction),
            rgba=_fmt_vec(obj.rgba),
        )

    return assets, body


def add_screw_constraints(root: ET.Element, objects: list[ObjectSpec]) -> None:
    """Couple actual axial travel to hinge rotation in both the live scene and previews."""
    screws = [o for o in objects if o.hinge and o.hinge.lead_m_per_turn]
    if screws:
        equality = ET.SubElement(root, "equality")
        for obj in screws:
            lead = obj.hinge.lead_m_per_turn / (2 * np.pi)
            ET.SubElement(equality, "joint", joint1=f"{obj.name}_advance",
                          joint2=f"{obj.name}_hinge", polycoef=f"0 {lead} 0 0 0",
                          solref="0.004 1")


def compose_scene_mjcf(
    scene_spec: SceneSpec,
    output_path: Path,
    *,
    sim_dt: float = 0.002,
    gravity: list[float] | None = None,
    robot_config: RobotConfig | None = None,
) -> tuple[Path, RobotConfig]:
    """Compose a standalone MJCF file ready for `unisim.create_backend("motrix", ...)`."""
    robot = robot_config or load_robot_config(scene_spec.robot_id, hand_mode=scene_spec.hand_mode)
    if scene_spec.hand_mode not in robot.supported_modes or (robot.arm_joint_names and not robot.eef_body):
        raise ValueError(f"{robot.robot_id} requires an end-effector body and a supported hand mode")
    grav = gravity or [0.0, 0.0, -9.81]

    mj = ET.Element("mujoco", model=f"cbench_{robot.robot_id}")
    ET.SubElement(mj, "compiler", angle="radian")
    ET.SubElement(
        mj,
        "option",
        timestep=f"{sim_dt:.6f}",
        gravity=_fmt_vec(grav),
        iterations="50",
        tolerance="1e-8",
    )

    contacts = ET.Element("contact")
    base_pose = scene_spec.initial_robot_base_pose
    if scene_spec.dual_base is not None:
        if robot.bimanual is None or base_pose is not None:
            raise ValueError("dual_base requires a bimanual scene without a separate root pose")
        rig = robot.bimanual.placed(scene_spec.dual_base)
        robot = robot.model_copy(update={"bimanual": rig})
        base_pose = Pose6D(pos=[0, 0, rig.base_z_m])
    robot_assets, palm_body, robot_acts, robot_defaults = _load_robot_elements(
        robot, scene_spec.initial_hand_pose, base_pose, contacts=contacts
    )
    if scene_spec.arm_home_xy is not None and (
        robot.mount is None or scene_spec.initial_robot_base_pose is not None
    ):
        raise ValueError("Wrist XY requires a mounted arm without an explicit base pose")
    if robot.mount is not None and scene_spec.initial_robot_base_pose is None:
        _place_on_table(palm_body, robot, scene_spec)
    for d in robot_defaults:
        mj.append(d)

    asset_el = ET.SubElement(mj, "asset")
    wb_el = ET.SubElement(mj, "worldbody")
    act_el = ET.SubElement(mj, "actuator")

    bg_assets, bg_world = build_background_elements(scene_spec.background)
    for a in bg_assets + robot_assets:
        asset_el.append(a)
    for w in bg_world:
        wb_el.append(w)

    if robot.arm_joint_names:
        # A terminal site's world Jacobian covers the whole branch, including
        # bodies below MJCF frames. Sites have neither mass nor collisions.
        for body in palm_body.iter("body"):
            if body.get("name") == robot.eef_body or body.find(".//body") is None:
                ET.SubElement(
                    body, "site", name="cbench_ik_" + body.attrib["name"],
                    pos="0 0 0", size="0.001", rgba="0 0 0 0",
                )
    wb_el.append(palm_body)

    for obj in scene_spec.objects:
        obj_assets, obj_body = build_object_element(obj)
        for a in obj_assets:
            asset_el.append(a)
        wb_el.append(obj_body)

    if len(contacts):
        mj.append(contacts)

    add_screw_constraints(mj, scene_spec.objects)

    for a in robot_acts:
        act_el.append(a)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mj).write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path, robot
