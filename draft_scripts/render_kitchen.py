"""Render an object-only or robot replay from a recorded Motrix episode. No sim steps or synthetic object tracks."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj

W, H = 960, 720
FPS = 25
# Look-at XYZ, distance, elevation, azimuth.
SHOTS = {
    "pot_transport": (
        "双手搬锅",
        [0, 0.055, 0.057, 0.95, -36, 119],
        ["双手抬起锅底至少 30 mm", "倾角 ≤ 5°，落点偏差 ≤ 20 mm", "落桌后稳定 0.50 秒"],
        [
            ("height_mm", "锅底高度", "mm"),
            ("tilt_deg", "倾角", "°"),
            ("error_mm", "中心偏差", "mm"),
            ("supported", "桌面支撑", ""),
        ],
    ),
    "bottle_scanning": (
        "瓶身扫码",
        [0, 0.065, 0.126, 0.85, -19, 124],
        ["双手持物离桌，光轴命中条码", "距离 80–200 mm，夹角 ≤ 15°", "连续对准 0.30 秒"],
        [
            ("clearance_mm", "最低间隙", "mm"),
            ("range_mm", "扫码距离", "mm"),
            ("angle_deg", "入射角", "°"),
            ("aligned", "命中且对准", ""),
        ],
    ),
    "pan_stirring": (
        "锅铲搅拌",
        [0, 0.079, 0.06, 0.87, -53, 105],
        ["扶稳锅，铲面同向绕行一圈", "锅位移 ≤ 20 mm，倾角 ≤ 5°", "推动两块食材各至少 20 mm"],
        [
            ("turn_deg", "同向绕行", "°"),
            ("moved", "已推动", "块"),
            ("shift_mm", "锅位移", "mm"),
            ("tilt_deg", "锅倾角", "°"),
        ],
    ),
    "water_filling": (
        "十字水龙头接水",
        [0.012, 0.026, 0.155, 0.74, -15, 101],
        ["持杯对准，旋开再关紧手轮", "150 ± 10 mL，洒出 ≤ 5 mL", "关阀后直立稳定 0.50 秒"],
        [
            ("offset_mm", "杯口偏差", "mm"),
            ("flow_ml_s", "出水流量", "mL/s"),
            ("cup_ml", "杯内水量", "mL"),
            ("spill_ml", "洒出", "mL"),
        ],
    ),
}


@lru_cache(None)
def font(size, bold=False):
    path = Path(os.getenv("CBENCH_CJK_FONT_DIR", "/usr/share/fonts/opentype/noto"))
    return ImageFont.truetype(
        str(path / ("NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc")), size, index=2
    )


def panel(frame, f, report):
    task = report["task_id"]
    title, _, rules, fields = SHOTS[task]
    canvas = Image.new("RGB", (1280, H), "#f6f7f3")
    canvas.paste(frame)
    d = ImageDraw.Draw(canvas)
    ink, sub, jade = "#172933", "#526775", "#00796d"

    def label(x, y, s, size=19, c=ink, b=False, right=False):
        d.text((x, y), s, font=font(size, b), fill=c, anchor="rm" if right else "lm")

    x, end = W + 23, 1257
    label(x, 38, "TRACK  05     /     MOTRIX", 16, jade, True)
    label(x, 88, title, 34, ink, True)
    label(x, 137, "物体回放 · 实测", 18, sub)
    label(end, 137, f"{f['time_s']:.2f} s", 18, sub, right=True)
    d.line([x, 167, end, 167], fill="#cbd9d6", width=2)
    label(x, 206, "CheckSuccess", 21, ink, True)
    done = f["step"] == report["steps"]
    status = (
        "已通过"
        if f["success"]
        else "缺测"
        if report["missing_signals"] and done
        else "未通过"
        if done
        else "评测中"
    )
    label(end, 206, status, 21, jade if f["success"] else sub, True, True)
    m = f["metrics"]
    for i, (k, name, unit) in enumerate([("left", "左手接触", ""), ("right", "右手接触", ""), *fields]):
        val = m.get(k)
        s = (
            "—"
            if val is None
            else ("是" if val else "否")
            if isinstance(val, bool)
            else f"{val:.0f} {unit}"
            if unit == "块"
            else f"{val:.1f} {unit}"
        )
        if s.startswith("-0.0 "):
            s = s[1:]
        label(x, 254 + i * 43, name, c=sub)
        label(end, 254 + i * 43, s, 20, jade if val is True else ink, True, True)
    d.line([x, 503, end, 503], fill="#cbd9d6", width=2)
    for i, s in enumerate(rules):
        label(x, 539 + 33 * i, s, 18, ink)
    label(x, 666, f"得分  {f['score'] if f['score'] is None else int(f['score'])} / 100", 20, jade, True)
    if task != "pan_stirring":
        label(end, 666, f"保持 {f['held']:.2f} s", 18, sub, right=True)
    return np.asarray(canvas)


def load(out):
    root = ET.parse(out / "scene.xml").getroot()
    for a in root.findall("asset/*[@file]"):
        a.set("file", str((out / a.get("file")).resolve()))
    ET.SubElement(
        root.find("asset"),
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".46 .61 .73",
        rgb2=".87 .9 .92",
        width="512",
        height="3072",
    )
    world = root.find("worldbody")
    for g in world.find("body[@name='dual_base']").iter("geom"):
        if (
            g.get("group") == "3"
            or g.get("class", "").endswith("_collision")
            or ("wuji2:" in g.get("mesh", "") and g.get("group") != "1")
        ):
            g.set("group", "3")
        else:
            g.set("group", "4")
    ET.SubElement(
        world,
        "light",
        pos="-.5 -.6 2",
        dir=".25 .3 -1",
        diffuse=".52 .5 .46",
        specular=".18 .17 .15",
        cutoff="65",
        exponent="1",
        castshadow="true",
    )
    ET.SubElement(world, "light", pos=".6 1 2", dir="-.3 -.5 -1", diffuse=".29 .32 .35", castshadow="false")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = H
    model.vis.global_.fovy = 34
    model.vis.quality.shadowsize = 2048
    model.vis.map.znear = 0.001
    model.vis.headlight.ambient[:] = 0.50
    model.vis.headlight.diffuse[:] = 0.19
    return model


def overlay(scene, data, report, f):
    """Liquid and beam are visual annotations reconstructed from the measured state."""

    def cylinder(a, b, r, color):
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_CYLINDER,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            np.array(color, dtype=np.float32),
        )
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CYLINDER, r, np.array(a), np.array(b))
        scene.ngeom += 1

    p = report["params"]
    m = f["metrics"]
    if report["task_id"] == "water_filling" and "top" in p:
        # Archive compatibility for vertical-slide traces predating particle recording.
        cup = data.body("cup")
        vol = m.get("cup_ml")
        if vol:
            a = cup.xpos + cup.xmat.reshape(3, 3)[:, 2] * p["floor"]
            cylinder(
                a, a + [0, 0, vol * 1e-6 / (np.pi * p["radius"] ** 2)], 0.034, [0.03, 0.47, 0.95, 0.88]
            )
        flow = m.get("flow_ml_s")
        if flow:
            b = np.array(p["nozzle"])
            cylinder(
                b, [*b[:2], cup.xpos[2] + 0.012], 0.0045 * np.sqrt(flow / p["flow"]), [0.15, 0.66, 1, 0.88]
            )
    if report["task_id"] == "bottle_scanning" and m.get("lifted"):
        gun = data.body("scanner")
        rot = gun.xmat.reshape(3, 3)
        a = gun.xpos + rot @ p["lens"]
        length = m["range_mm"] * 0.001 if m["aligned"] else 0.09
        # The scoring plane is in front of the curved sticker. Draw the beam up to the paper.
        label = data.model.geom("bottle_label")
        if m["aligned"] and label.type[0] == mj.mjtGeom.mjGEOM_MESH:
            hit = mj.mj_rayMesh(data.model, data, label.id, a, -rot[:, 0])
            if hit > 0:
                length = hit
        cylinder(a, a - rot[:, 0] * length, 0.0016, [1, 0.04, 0.015, 0.85])


def draw_particles(renderer, model, data, cam, opt, rgb, points):
    """Use D04-2 optical thickness and refraction on measured MLS-MPM particles."""
    from wuji_bench.runtime.scene_cameras import CameraView, draw_water

    if not len(points):
        return
    # The transparent glass must not mask the stream in the opaque depth pass.
    glass = model.geom("cup_glass")
    alpha = glass.rgba[3]
    glass.rgba[3] = 0
    renderer.enable_depth_rendering()
    try:
        renderer.update_scene(data, camera=cam, scene_option=opt)
        depth = renderer.render()
        view = mj.mjv_averageCamera(*renderer.scene.camera)
        camera = CameraView(
            view.pos,
            np.cross(view.forward, view.up),
            view.up,
            view.forward,
            H / (2 * np.tan(np.deg2rad(model.vis.global_.fovy) / 2)),
        )
        draw_water(rgb, depth, camera, points, studio=True)
    finally:
        renderer.disable_depth_rendering()
        glass.rgba[3] = alpha


def render(out, preview=False, robot=False):
    report = json.loads((out / "result.json").read_text())
    trace = json.loads((out / "trace.json").read_text())
    name = report["task_id"]
    if (
        report["backend"] != "motrix"
        or trace[-1]["step"] != report["steps"]
        or bool(report["success"]) != trace[-1]["success"]
    ):
        raise ValueError("Trace and Motrix report must match")
    model = load(out)
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    close = np.array(SHOTS[name][1])
    opt.geomgroup[4] = int(robot)
    side_wheel = (
        name == "water_filling" and report["params"].get("full_rad") and model.jnt_axis[-1, 0] > 0.99
    )
    if side_wheel:
        close = [0.012, 0.04, 0.152, 0.76, -16, 133]
    with ExitStack() as stack:
        renderer = stack.enter_context(mj.Renderer(model, height=H, width=W))
        water = None
        if name == "water_filling" and "full_rad" in report["params"]:
            water = stack.enter_context(np.load(out / "water.npz"))

        def view(f, pose):
            cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = pose[:3], *pose[3:]
            renderer.update_scene(data, camera=cam, scene_option=opt)
            overlay(renderer.scene, data, report, f)
            rgb = renderer.render().copy()
            if water is not None:
                draw_particles(renderer, model, data, cam, opt, rgb, water[str(f["step"])])
            return rgb

        def frame(f):
            data.qpos[:] = f["qpos"]
            mj.mj_forward(model, data)
            if not robot:
                return panel(Image.fromarray(view(f, close)), f, report)
            if not side_wheel:
                return view(f, [0, 0.025, 0.202, 1.19, -15, 87])
            # Synchronized wide view and close-up of the active hand.
            wide = view(f, [0, -0.29, 0.082, 1.89, -21, 237])
            if f["metrics"].get("positioned") or f["metrics"].get("opened"):
                detail = view(f, [0.204, 0.000, 0.16, 0.54, -22, 232])
            else:
                detail = view(f, [data.body("cup").xpos[0] - 0.032, 0.004, 0.140, 0.62, -19, 307])
            wide[:, -3:] = 240
            return np.concatenate([wide, detail[:, 240:720]], axis=1)

        suffix = "demo" if robot else "checksuccess"
        if preview:
            for index in (0, len(trace) * 3 // 4, -1):
                im = Image.fromarray(frame(trace[index]))
                im.resize((800, round(800 * im.height / im.width))).save(out / f"{suffix}_{index}.png")
            return
        path = out / f"{name}_{suffix}.mp4"
        with imageio.get_writer(
            path, fps=FPS, codec="libx264", quality=8, macro_block_size=1, pixelformat="yuv420p"
        ) as video:
            for f in trace:
                if f["step"] % 2 == 0 or f is trace[-1]:
                    image = frame(f)
                    video.append_data(image)
            Image.fromarray(image).save(out / ("demo.png" if robot else "preview.png"))
            for _ in range(FPS):
                video.append_data(image)


def render_reach(out, preview=False):
    """Render an independent, unscored reach probe with measured finger locations."""
    report = json.loads((out / "reach.json").read_text())
    trace = json.loads((out / "motion.json").read_text())
    name = report["task_id"]
    model = load(out)
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    opt.geomgroup[4] = 1
    wide = [0, 0.02, -0.28, 3.78, -9, 158]
    close = [0, 0.05, 0.21, 1.55, -24, 266]
    with mj.Renderer(model, height=H, width=1280) as renderer:

        def frame(f, view):
            data.qpos[:] = f["qpos"]
            mj.mj_forward(model, data)
            cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = view[:3], *view[3:]
            renderer.update_scene(data, camera=cam, scene_option=opt)
            scene = renderer.scene
            for goal, color in zip(f["targets"], [[0.05, 0.94, 0.76, 0.76], [1, 0.53, 0.09, 0.8]]):
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    g,
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.015),
                    np.array(goal),
                    np.eye(3).flatten(),
                    np.array(color, dtype=np.float32),
                )
                scene.ngeom += 1
            im = Image.fromarray(renderer.render().copy())
            draw = ImageDraw.Draw(im)
            draw.rounded_rectangle((24, 22, 527, 78), radius=12, fill="#112c3a")
            draw.text(
                (43, 49),
                SHOTS[name][0] + "   /   双臂可达性 · 不计分",
                font=font(24, True),
                fill="white",
                anchor="lm",
            )
            if view is wide:
                draw.text(
                    (32, 106),
                    f"桌前落地安装    基座低于桌面 {abs(report['base_z_m']) * 100:.0f} cm",
                    font=font(23, True),
                    fill="#112c3a",
                    anchor="lm",
                )
            draw.rounded_rectangle((24, 638, 1256, 698), radius=12, fill="#112c3a")
            draw.text((44, 667), f["region"], font=font(22, True), fill="white", anchor="lm")
            for i, (side, color) in enumerate([("左", "#62efd0"), ("右", "#ffc05e")]):
                draw.text(
                    (520 + 340 * i, 667),
                    f"{side}指尖参考点   {f['distance_mm'][i]:.1f} mm",
                    font=font(21),
                    fill=color,
                    anchor="lm",
                )
            return im

        side = frame(trace[0], wide)
        side.save(out / "side.png")
        frame(trace[-1], close).save(out / "near.png")
        if preview:
            return
        with imageio.get_writer(
            out / "reach.mp4",
            fps=FPS,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            pixelformat="yuv420p",
        ) as video:
            for _ in range(12):
                video.append_data(np.asarray(side))
            for f in trace:
                if f["step"] % 2 and f is not trace[-1]:
                    continue
                im = frame(f, wide if f["step"] < 62 else close)
                video.append_data(np.asarray(im))
            for _ in range(15):
                video.append_data(np.asarray(im))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--reach", action="store_true")
    ap.add_argument("--robot", action="store_true", help="Show actual robot motion in a separate video")
    args = ap.parse_args()
    if args.reach:
        render_reach(args.out, args.preview)
    else:
        render(args.out, args.preview, args.robot)
