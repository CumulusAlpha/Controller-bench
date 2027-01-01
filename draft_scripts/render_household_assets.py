"""Optional Blender 5 studio view of the actual STL assets, outside evaluation."""

from math import radians
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "runs/household"
OUT.mkdir(exist_ok=True, parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.render.resolution_x = 1680
scene.render.resolution_y = 1080
scene.render.resolution_percentage = 100
scene.world = bpy.data.worlds.new("Soft fill")
scene.world.color = (0.21, 0.24, 0.28)
scene.view_settings.look = "AgX - Medium High Contrast"
prefs = bpy.context.preferences.addons["cycles"].preferences
if prefs.get_device_types(bpy.context)[1]:
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    if any(dev.use for dev in prefs.devices):
        scene.cycles.device = "GPU"


def surface(name, color, roughness, metal=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metal
    tex = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 185
    noise.inputs["Detail"].default_value = 2
    link(tex.outputs["Object"], noise.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.23
    bump.inputs["Distance"].default_value = 0.0018
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if not metal:
        wood = nodes.new("ShaderNodeTexImage")
        wood.image = bpy.data.images.load(
            str(BASE / "assets/tools/textures/walnut.png")
        )
        link(tex.outputs["UV"], wood.inputs["Vector"])
        link(wood.outputs["Color"], bsdf.inputs["Base Color"])
        link(wood.outputs["Color"], bump.inputs["Height"])
        bump.inputs["Distance"].default_value = 0.025
    return mat


def place(name, position, rotation, material, bevel):
    path = BASE / "assets/tools/meshes/turning" / (name + ".stl")
    bpy.ops.wm.stl_import(filepath=str(path), global_scale=100.0)
    obj = bpy.context.object
    obj.rotation_euler = rotation.to_euler()
    obj.location = position
    obj.data.materials.append(material)
    edge = obj.modifiers.new("Machined edges", "BEVEL")
    edge.width = bevel
    edge.segments = 4
    edge.harden_normals = True
    obj.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return obj


def rotate(degrees, axis):
    return Matrix.Rotation(radians(degrees), 3, axis)


bpy.ops.mesh.primitive_plane_add(size=22)
bpy.context.object.data.materials.append(
    surface("Walnut", (0.23, 0.13, 0.055), 0.56, 0.0)
)
bpy.context.object.rotation_euler.z = 0.1
place(
    "house_key",
    (0.68, 1.69, 0.11),
    rotate(-63, "Z") @ rotate(90, "X"),
    surface("Rolled brass", (0.88, 0.54, 0.17), 0.32),
    0.018,
)
place(
    "m8_pan",
    (2.31, -0.12, 0.723),
    rotate(40, "Z") @ rotate(83, "Y") @ rotate(40, "Z"),
    surface("Zinc", (0.63, 0.69, 0.76), 0.24),
    0.009,
)


def aim(obj, point):
    obj.rotation_euler = (
        (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


for pos, w, h, power, tint in [
    ((-4, -3, 7), 5, 4, 480, (1, 0.92, 0.82)),
    ((4, 3, 4), 1.6, 6, 420, (0.78, 0.88, 1)),
    ((-2, 5, 6), 6, 1, 320, (1, 0.95, 0.87)),
    ((6, -4, 1), 1, 4, 180, (1, 1, 1)),
]:
    bpy.ops.object.light_add(type="AREA", location=pos)
    lamp = bpy.context.object
    lamp.data.energy = power
    lamp.data.color = tint
    lamp.data.shape = "RECTANGLE"
    lamp.data.size = w
    lamp.data.size_y = h
    aim(lamp, (0, 0, 0))
bpy.ops.object.camera_add(location=(2, -8, 13))
cam = bpy.context.object
scene.camera = cam
cam.data.lens = 62
aim(cam, (-0.38, 0.20, 0.22))
scene.render.filepath = str(OUT / "hardware.png")
bpy.ops.render.render(write_still=True)
