"""Offline symmetric base search on the assembled MJCF, with no per-arm IK formulas."""

from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import WORKBENCH_HEIGHT_M, compose_scene_mjcf
from .types import DualBase, RobotConfig, SceneSpec

SIDES = ("left", "right")
# A radian of rotation carries the same cost as 30 cm of translation.
LENGTH = 0.30


def parse_poses(raw: dict) -> dict:
    """One or two simultaneous world wrist targets per named keyframe."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a nonempty mapping of named hand poses")
    frames = {}
    for name, targets in raw.items():
        if (
            not isinstance(name, str)
            or not isinstance(targets, dict)
            or not targets
            or targets.keys() - set(SIDES)
        ):
            raise ValueError(f"Expected left and/or right wrist at {name!r}")
        frames[name] = {}
        for side, values in targets.items():
            v = np.asarray(values, dtype=float)
            if (
                v.shape != (7,)
                or not np.isfinite(v).all()
                or not np.isclose(np.linalg.norm(v[3:]), 1, atol=1e-5)
            ):
                raise ValueError(f"{name}.{side}: expected XYZ and a unit WXYZ quaternion")
            frames[name][side] = (v[:3], Rotation.from_quat(np.roll(v[3:], -1)))
    return frames


class Chain:
    """Use the actual wrist body, including both flange-mount and mount-wrist offsets."""

    def __init__(self, model, side, chain):
        prefix = side + "_"
        self.base = model.body(prefix + chain.base_body).id
        self.wrist = model.body(prefix + chain.eef_body).id
        names = [prefix + name for name in chain.arm_joint_names]
        joints = np.array([model.joint(n).id for n in names])
        self.q = model.jnt_qposadr[joints]
        self.dof = model.jnt_dofadr[joints]
        self.home = np.array(chain.default_qpos[: len(names)])
        self.links = set(model.jnt_bodyid[joints])
        self.bodies = {i for i in range(model.nbody) if model.body(i).name.startswith(prefix)}
        self.elbow = model.jnt_bodyid[joints[(len(joints) - 1) // 2]]
        self.low, self.high = model.jnt_range[joints].T.copy()
        for i, j in enumerate(joints):
            if model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Expected a revolute joint for {names[i]}")
            if not model.jnt_limited[j]:
                self.low[i], self.high[i] = self.home[i] + np.array([-np.pi, np.pi])
            a = list(model.actuator_trnid[:, 0]).index(j)
            if model.actuator_ctrllimited[a]:
                lo, hi = model.actuator_ctrlrange[a]
                self.low[i], self.high[i] = max(self.low[i], lo), min(self.high[i], hi)
        # Deterministic restarts cover different elbow branches and redundant wrists.
        self.seeds = [self.home, *np.random.default_rng(0).uniform(self.low, self.high, (10, len(names)))]
        self.center = (self.low + self.high) / 2
        self.span = self.high - self.low
        self.jac = np.empty((6, model.nv))

    def solve(self, model, data, target, seed):
        xyz, rot = target
        data.qpos[self.q] = np.clip(seed, self.low, self.high)
        for _ in range(55):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            dp = xyz - data.xpos[self.wrist]
            dr = (rot * Rotation.from_matrix(data.xmat[self.wrist].reshape(3, 3)).inv()).as_rotvec()
            mj.mj_jacBody(model, data, self.jac[:3], self.jac[3:], self.wrist)
            jac = self.jac[:, self.dof]
            jac[:3] /= LENGTH
            q = data.qpos[self.q]
            if np.linalg.norm(dp) < 0.0001 and np.linalg.norm(dr) < 0.001:
                sigma = np.linalg.svd(jac, compute_uv=False)[-1]
                margin = np.min(2 * np.minimum(q - self.low, self.high - q) / (self.high - self.low))
                forward = data.xpos[self.elbow, 1] - data.xpos[self.base, 1]
                return q, np.array([sigma, margin, forward])
            # Bias redundant joints away from their limits in the null space.
            center = 0.15 * (self.center - q) / self.span if len(q) > 6 else np.zeros_like(q)
            err = np.r_[dp / LENGTH, dr]
            delta = center + jac.T @ np.linalg.solve(jac @ jac.T + 0.001 * np.eye(6), err - jac @ center)
            blocked = ((q <= self.low) & (delta < 0)) | ((q >= self.high) & (delta > 0))
            if blocked.any():
                jac[:, blocked] = 0
                delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.001 * np.eye(6), err)
            updated = np.clip(q + delta / max(1, np.linalg.norm(delta) / 0.45), self.low, self.high)
            if np.linalg.norm(updated - q) < 1e-7:
                break
            data.qpos[self.q] = updated
        return None


class BaseSearch:
    def __init__(self, scene: SceneSpec, robot: RobotConfig, poses: dict):
        self.poses = parse_poses(poses)
        self.robot = robot
        self.scene = scene.model_copy(deep=True)
        self.scene.robot_id = robot.robot_id
        self.scene.initial_robot_base_pose = None
        self.scene.initial_robot_qpos = None
        self.scene.dual_base = DualBase(left=(-0.4, 0, 0), right=(0.4, 0, 0))
        self.radius = max(robot.bimanual.left.base_radius_m, robot.bimanual.right.base_radius_m)
        # Supports move with the base. Static props in the source episode would
        # otherwise test the new arms against the previous assembly's posts.
        bg = self.scene.background
        posts = {s + "_" + k for s in SIDES for k in ("foot", "flange", "post")}
        self.pedestals = any(g["name"] in posts for g in bg.static_props)
        bg.static_props = [g for g in bg.static_props if g["name"] not in posts]
        with TemporaryDirectory() as folder:
            path, _ = compose_scene_mjcf(self.scene, Path(folder) / "search.xml", robot_config=robot)
            self.model = mj.MjModel.from_xml_path(str(path))
        if bg.preset == "empty":
            # Scene composition adds a legacy floor at -5 cm even without a table.
            # Robot-only searches have no world origin or floor constraint.
            floor = self.model.geom("bench_floor")
            floor.contype[0] = floor.conaffinity[0] = 0
        self.data = mj.MjData(self.model)
        self.chains = {s: Chain(self.model, s, getattr(robot.bimanual, s)) for s in SIDES}
        self.links = set.union(*(c.links for c in self.chains.values()))
        for name, q in zip(robot.joint_names, robot.default_qpos, strict=True):
            self.data.joint(name).qpos[0] = q

    def colliding(self, links, ignore=()):
        # Fingers may deliberately touch a task object.
        mj.mj_fwdPosition(self.model, self.data)
        for contact in self.data.contact:
            if contact.dist < 0:
                a, b = self.model.geom_bodyid[contact.geom]
                if (a in links or b in links) and a not in ignore and b not in ignore:
                    return True
        return False

    @staticmethod
    def score(metrics):
        sigma, margin, forward = metrics
        return float(0.65 * sigma + 0.2 * margin + 0.15 * np.clip(forward / 0.15, 0, 1))

    def solve_side(self, side):
        chain = self.chains[side]
        other = self.chains["right" if side == "left" else "left"]
        ignore = other.bodies
        rejected = "ik"
        best = None
        for seed in chain.seeds:
            quality = []
            path = {}
            q = seed
            for name, targets in self.poses.items():
                if side not in targets:
                    continue
                solution = chain.solve(self.model, self.data, targets[side], q)
                if solution is None:
                    break
                q, metrics = solution
                if self.colliding(chain.links, ignore):
                    rejected = "collision"
                    break
                path[name] = q.tolist()
                quality.append(metrics)
            else:
                if not quality:
                    return {}, None
                worst = np.min(quality, axis=0)
                if best is None or self.score(worst) > self.score(best[1]):
                    best = (path, worst)
                if best[1][1] > 0.04 and best[1][2] > 0.05:
                    break
        return best or rejected

    def evaluate(self, base):
        bg = self.scene.background
        x, y, z = base.right
        radius = max(self.radius, 0.149) if self.pedestals else self.radius
        if x < radius or (
            self.pedestals
            and (
                y + radius >= bg.table_center_xy[1] - bg.table_size_xy[1] / 2
                or z + WORKBENCH_HEIGHT_M <= 0.072
            )
        ):
            return "mount"
        for s, chain in self.chains.items():
            self.model.body_pos[chain.base] = getattr(base, s)
            self.data.qpos[chain.q] = chain.home
        quality = []
        solutions = {name: {} for name in self.poses}
        for s in SIDES:
            result = self.solve_side(s)
            if isinstance(result, str):
                return result
            path, metrics = result
            if path:
                quality.append(metrics)
                for name, q in path.items():
                    solutions[name][s] = q
        for frame in solutions.values():
            for s, chain in self.chains.items():
                self.data.qpos[chain.q] = frame.get(s, chain.home)
            if self.colliding(self.links):
                return "collision"
        sigma, margin, forward = np.min(quality, axis=0)
        score = self.score((sigma, margin, forward))
        return {
            "base": base.model_dump(mode="json"),
            "spacing_m": base.spacing,
            "score": float(score),
            "min_sigma": float(sigma),
            "min_joint_margin": float(margin),
            "min_elbow_forward_m": float(forward),
            "arm_qpos": solutions,
        }

    def search(self, spacings, ys, zs, *, refine=True):
        counts = Counter()
        seen = set()
        results = []

        def sample(spacing, y, z):
            key = tuple(round(float(v), 7) for v in (spacing, y, z))
            if key in seen:
                return
            seen.add(key)
            spacing, y, z = key
            result = self.evaluate(DualBase(left=(-spacing / 2, y, z), right=(spacing / 2, y, z)))
            if isinstance(result, str):
                counts[result] += 1
            else:
                results.append(result)

        for point in product(spacings, ys, zs):
            sample(*point)
        results.sort(key=lambda r: -r["score"])
        if refine:
            for r in results[:3]:
                center = (r["spacing_m"], *r["base"]["right"][1:])
                axes = []
                for value, grid in zip(center, (spacings, ys, zs), strict=True):
                    axes.append(
                        [v for v in (value - 0.02, value, value + 0.02) if min(grid) <= v <= max(grid)]
                    )
                for point in product(*axes):
                    sample(*point)
            results.sort(key=lambda r: -r["score"])
        return {
            "robot_id": self.robot.robot_id,
            "tested": len(seen),
            "rejected": dict(counts),
            "valid": len(results),
            "candidates": results[:3],
        }
