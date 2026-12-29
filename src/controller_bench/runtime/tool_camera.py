"""Optional RGB snapshots of a live Motrix scene, without advancing physics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..core.sim_backend import UniLabSimWrapper
    from ..core.types import CameraConfig


class CameraUnavailable(RuntimeError):
    """The requested public RGB camera could not provide a frame."""


def render_rgb(sim: UniLabSimWrapper | None, camera: CameraConfig) -> np.ndarray:
    """Copy one measured pose into a temporary rendering model, never step it."""
    if sim is None or not hasattr(sim, "mjcf_path") or not hasattr(sim, "backend"):
        raise CameraUnavailable("The simulator has no renderable scene")
    try:
        import mujoco as mj
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise CameraUnavailable("RGB rendering requires MuJoCo and an OpenGL context") from exc

    qpos = sim.backend.get_state_views(("qpos",))["qpos"][0].cpu().numpy()
    try:
        model = mj.MjModel.from_xml_path(str(sim.mjcf_path))
        if qpos.shape != (model.nq,) or not np.isfinite(qpos).all():
            raise ValueError("Camera pose data does not match the live scene")
        model.vis.global_.offwidth = camera.width
        model.vis.global_.offheight = camera.height
        data = mj.MjData(model)
        data.qpos[:] = qpos
        mj.mj_fwdPosition(model, data)
        with mj.Renderer(model, height=camera.height, width=camera.width) as renderer:
            renderer.update_scene(data, camera=camera.name)
            return renderer.render().copy()
    except (mj.FatalError, RuntimeError, OSError, ValueError) as exc:
        raise CameraUnavailable("Unable to render the declared camera") from exc
