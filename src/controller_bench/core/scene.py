"""Dynamic MJCF scene composer for UniLab[Motrix] (supports robot, objects, and reserved backgrounds)."""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from .registry import REPO_ROOT, load_robot_config
from .types import BackgroundSpec, ObjectSpec, Pose6D, RobotConfig, SceneSpec


def resolve_robot_mjcf(robot: RobotConfig) -> Path | None:
    """Resolve the first existing MJCF file from a robot config."""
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
    configured = os.environ.get("WUJI2_MODEL_DIR")
    if configured:
        path = Path(configured).expanduser() / "body/mjcf/right.xml"
    else:
        path = REPO_ROOT / "assets/robots/mjcf/wuji2/right.xml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set WUJI2_MODEL_DIR to a hand2_2 directory")
    return path.resolve()


def _inline_hand_attachment(root: ET.Element, model_dir: Path, robot: RobotConfig) -> None:
    """Expose a mounted hand to UniSim's XML joint inventory while preserving its frames."""
    mount = root.find(".//attach/..")
    if mount is None:
        if robot.mounted_hand_model:
            raise ValueError("Wuji2 requires a UR5e hand attachment frame")
        return
    if len(root.findall(".//attach")) != 1:
        raise ValueError("Expected a single mounted hand")
    attach = mount.find("attach")
    asset = root.find("asset")
    model = root.find(f"asset/model[@name='{attach.attrib['model']}']")
    if model is None or not model.get("file"):
        raise ValueError("Mounted hand requires a named MJCF model asset")
    if robot.mounted_hand_model:
        hand_path = resolve_wuji2_right()
        attach.set("body", "r_mount")
        attach.set("prefix", "wuji2:")
    else:
        hand_path = (model_dir / model.attrib["file"]).resolve()
    hand = ET.parse(hand_path).getroot()
    palm = hand.find(f"worldbody/body[@name='{attach.attrib['body']}']")
    if palm is None:
        raise ValueError(f"Missing hand root in {hand_path}")
    prefix = attach.get("prefix", "")
    if robot.mounted_hand_model:
        if hand.get("model") != robot.mounted_hand_model:
            raise ValueError(f"Expected {robot.mounted_hand_model} at {hand_path}")
        # Bolt the Hand 2.2 base directly to the UR flange. The vendor arm
        # includes a separate legacy docking body, inertia and collision mesh.
        wrist = root.find(".//body[@name='wrist_3_link']")
        if wrist is None:
            raise ValueError("UR5e wrist_3_link is required for Wuji2")
        flange = wrist.find("site[@name='attachment_site']")
        docking = wrist.find("frame/body[@name='wuji_mount']/..")
        if flange is None or docking is None:
            raise ValueError("Expected a UR5e flange and removable docking frame")
        wrist.remove(docking)
        flange.set("rgba","0 0 0 0")
        for mesh in asset.findall("mesh[@name='wuji_docking_mesh']"):
            asset.remove(mesh)
        # Local -Z of Wuji2 follows the positive Y axis of wrist_3_link.
        palm.set("pos",flange.attrib["pos"])
        palm.set("quat","0.7071067812 0.7071067812 0 0")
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
            mesh_dir = bundle / "meshes/robots/wuji2/right"
    asset.remove(model)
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
    if robot.mounted_hand_model:
        wrist.append(palm)
    else:
        mount.remove(attach)
        mount.append(palm)
    actuators = root.find("actuator")
    if actuators is None:
        raise ValueError("Arm model must declare its actuators")
    actuators.extend(hand.findall("actuator/*"))


def _load_robot_elements(
    robot: RobotConfig,
    hand_pose: Pose6D,
    base_pose: Pose6D | None = None,
    *,
    contacts: ET.Element,
) -> tuple[list[ET.Element], ET.Element, list[ET.Element], list[ET.Element]]:
    """Extract assets, root body, defaults, and actuators from a real robot MJCF (e.g. Wuji Hand 2)."""
    mjcf_path = resolve_robot_mjcf(robot)
    if mjcf_path is None:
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
    if act_el is not None:
        for a in list(act_el):
            actuators.append(copy.deepcopy(a))

    return assets, palm_body, actuators, defaults


def build_background_elements(bg: BackgroundSpec) -> tuple[list[ET.Element], list[ET.Element]]:
    """Build MJCF background assets and worldbody elements.

    Tracks 1-3 use `empty` or `tabletop`.
    Tracks 4-6 can supply `bg.mjcf_path`, `bg.static_props`, `bg.articulated_fixtures`,
    `bg.distractors`, and `bg.cameras` without changing the core scene composer.
    """
    assets: list[ET.Element] = []
    world_elems: list[ET.Element] = []

    # Ground plane
    world_elems.append(
        ET.Element(
            "geom",
            name="bench_floor",
            type="plane",
            pos="0 0 -0.05",
            size="3.0 3.0 0.05",
            rgba="0.92 0.93 0.95 1.0",
            friction="0.8 0.005 0.0001",
        )
    )

    if bg.preset in {"tabletop", "workbench", "kitchen", "lab"}:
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
                rgba="0.76 0.68 0.58 1.0",
                friction="0.85 0.005 0.0001",
            )
        )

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

    # Reserved hook: custom background MJCF (Tracks 4-6)
    if bg.mjcf_path and Path(bg.mjcf_path).exists():
        bg_root = ET.parse(bg.mjcf_path).getroot()
        bg_asset = bg_root.find("asset")
        if bg_asset is not None:
            for c in list(bg_asset):
                assets.append(copy.deepcopy(c))
        bg_wb = bg_root.find("worldbody")
        if bg_wb is not None:
            for c in list(bg_wb):
                world_elems.append(copy.deepcopy(c))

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
    """Build a free or vertically guided body, optionally with compound geometry."""
    assets: list[ET.Element] = []
    body = ET.Element(
        "body",
        name=obj.name,
        pos=_fmt_vec(obj.initial_pose.pos),
        quat=_fmt_vec(obj.initial_pose.quat_wxyz),
    )
    if guide := obj.vertical_slide:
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
            if part.shape == "mesh":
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


def compose_scene_mjcf(
    scene_spec: SceneSpec,
    output_path: Path,
    *,
    sim_dt: float = 0.002,
    gravity: list[float] | None = None,
    robot_config: RobotConfig | None = None,
) -> tuple[Path, RobotConfig]:
    """Compose a standalone MJCF file ready for `unisim.create_backend("motrix", ...)`."""
    robot = robot_config or load_robot_config(scene_spec.robot_id)
    if robot.arm_joint_names and (not robot.eef_body or scene_spec.hand_mode not in robot.supported_modes):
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
    robot_assets, palm_body, robot_acts, robot_defaults = _load_robot_elements(
        robot, scene_spec.initial_hand_pose, scene_spec.initial_robot_base_pose, contacts=contacts
    )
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

    for a in robot_acts:
        act_el.append(a)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mj).write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path, robot
