"""Render recorded Motrix poses only. No second dynamics solver or control loop."""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(path):
    root = ET.parse(path).getroot()
    wb = root.find("worldbody")
    wb.find("geom[@name='bench_table']").set("rgba", ".36 .455 .515 1")
    floor = wb.find("geom[@name='bench_floor']")
    floor.set("rgba", ".75 .82 .88 1")
    floor.set("size", "0 0 .05")
    for material in root.findall("asset/material"):
        if material.get("name") == "wuji2:matte_black":
            material.set("rgba", ".18 .21 .25 1")
    # Hide duplicate collision meshes; keep the Wuji visuals in group 1.
    for g in wb.iter("geom"):
        if g.get("mesh", "").startswith("wuji2:") and g.get("group") != "1":
            g.set("rgba", "0 0 0 0")
        if g.get("material") == "wuji2:matte_black":
            g.set("rgba", ".18 .21 .25 1")
    ET.SubElement(
        wb,
        "light",
        pos="-.65 1.15 1.9",
        dir=".34 -.35 -1",
        diffuse=".60 .59 .56",
        specular=".24 .24 .20",
        cutoff="42",
        exponent="1",
        castshadow="true",
    )
    ET.SubElement(
        wb,
        "light",
        pos=".80 -.2 1.25",
        dir="-.34 .40 -1",
        diffuse=".33 .36 .4",
        specular=".18 .2 .22",
        castshadow="false",
    )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.vis.global_.offwidth = model.vis.global_.offheight = 960
    model.vis.quality.shadowsize = 4096
    model.vis.global_.fovy = 34
    model.vis.map.znear = 0.005
    model.vis.headlight.ambient[:] = 0.44
    model.vis.headlight.diffuse[:] = 0.32
    return model


def render(out):
    model = load(out / "scene.xml")
    data = mj.MjData(model)
    poses = np.load(out / "qpos.npy")
    assert poses.shape[1] == model.nq
    camera = mj.MjvCamera()
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    views = [
        ([0, 0.38, 0.26], 1.66, -26, -137),
        ([-0.052, 0.652, 0.157], 0.637, -21, -128),
    ]
    sheet = Image.new("RGB", (1600, 1160), "#101e2b")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    samples = [0, 52, 79, 106, 122, len(poses) - 1]
    with (
        mj.Renderer(model, height=800, width=800) as renderer,
        imageio.get_writer(
            out / "hammer_nail.mp4",
            fps=50,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
        ) as video,
    ):
        for i, qpos in enumerate(poses):
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            images = []
            for target, distance, elevation, azimuth in views:
                camera.lookat[:] = target
                camera.distance = distance
                camera.elevation = elevation
                camera.azimuth = azimuth
                renderer.update_scene(data, camera=camera, scene_option=options)
                images.append(renderer.render().copy())
            frame = np.hstack(images)
            frame[:, 798:802] = [16, 30, 43]
            video.append_data(frame)
            if i == 106:
                Image.fromarray(frame).save(out / "scene.png")
            if i in samples:
                j = samples.index(i)
                x, y = (j % 3) * 534, (j // 3) * 580
                img = Image.fromarray(images[int(j != 0)]).resize((532, 532), Image.Resampling.LANCZOS)
                sheet.paste(img, (x, y))
                draw.text((x + 17, y + 543), f"{i / 50:.2f} s", font=font, fill="#d5e4eb")
                draw.text(
                    (x + 275, y + 543),
                    f"Nail travel   {qpos[-1] * 1000:5.1f} mm",
                    font=font,
                    fill="#ffba65",
                )
    sheet.save(out / "storyboard.jpg", quality=95)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
