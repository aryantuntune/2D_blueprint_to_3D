"""
blender_build.py
Full Blender pipeline: reads floorplan JSON, builds 3D geometry with PBR
materials, generates procedural furniture, integrates GIS terrain data,
and exports in multiple formats (.blend, .fbx, .gltf).

Usage (run with Blender):
    blender --background --python blender_build.py -- in.json --config config.ini --output_dir output
"""

import sys
import json
import math
import os

try:
    import bpy
    from mathutils import Vector, Matrix
except Exception as e:
    print("This script must be run inside Blender (bpy available). Error:", e)
    sys.exit(1)

# add project dir to path so we can import our modules
project_dir = os.path.dirname(os.path.abspath(__file__))
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

from materials import MaterialFactory
from furniture_generator import FurnitureGenerator
from door_window_generator import DoorWindowGenerator
from gis_integration import GISIntegrator
from config_loader import load_config, get_float, get_int, get_bool, get_list, get_float_tuple, get_str


def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False, confirm=False)
    for block in bpy.data.meshes:
        bpy.data.meshes.remove(block, do_unlink=True)
    for mat in bpy.data.materials:
        bpy.data.materials.remove(mat, do_unlink=True)


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def create_wall_from_polyline(points_mm, wall_thickness=200.0, wall_height=3000.0, name="Wall"):
    """Create a wall mesh by extruding a rectangular profile along line segments."""
    verts = []
    faces = []

    def perp_offset(p1, p2, half_w):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        l = math.hypot(dx, dy)
        if l == 0:
            return (0, 0)
        ux, uy = dx / l, dy / l
        return (-uy * half_w, ux * half_w)

    half_w = wall_thickness / 2.0

    for i in range(len(points_mm) - 1):
        p1 = points_mm[i]
        p2 = points_mm[i + 1]
        ox, oy = perp_offset(p1, p2, half_w)

        a = (p1[0] + ox, p1[1] + oy, 0)
        b = (p1[0] - ox, p1[1] - oy, 0)
        c = (p2[0] - ox, p2[1] - oy, 0)
        d = (p2[0] + ox, p2[1] + oy, 0)

        quad_base = [a, b, c, d]
        top_base = [(x, y, wall_height) for (x, y, z) in quad_base]
        idx0 = len(verts)
        verts.extend(quad_base)
        verts.extend(top_base)

        faces.append((idx0, idx0 + 1, idx0 + 2, idx0 + 3))      # bottom
        faces.append((idx0 + 4, idx0 + 5, idx0 + 6, idx0 + 7))  # top
        faces.append((idx0, idx0 + 3, idx0 + 7, idx0 + 4))       # side
        faces.append((idx0 + 1, idx0 + 5, idx0 + 6, idx0 + 2))   # side
        faces.append((idx0, idx0 + 1, idx0 + 5, idx0 + 4))       # end cap
        faces.append((idx0 + 3, idx0 + 2, idx0 + 6, idx0 + 7))   # end cap

    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def add_opening(opening, wall_height=3000.0, wall_thickness=200.0):
    """Create a boolean cutter box for a door/window opening."""
    cx, cy = opening["center_mm"]
    length = opening["length_mm"]
    angle = opening["angle_rad"]
    h = opening.get("height_mm", 2100)
    bottom = 0 if opening.get("type") == "door" else 900

    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, bottom + h / 2.0))
    box = bpy.context.active_object
    box.name = f"Opening_{opening.get('type', 'opening')}"
    box.scale = (length / 2.0, wall_thickness * 1.5, h / 2.0)
    box.rotation_euler[2] = angle
    return box


def boolean_subtract(target_obj, cutter_obj):
    mod = target_obj.modifiers.new(name="BooleanCut", type='BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = cutter_obj
    bpy.context.view_layer.objects.active = target_obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter_obj, do_unlink=True)


def create_ceiling(bounds, wall_height=3000.0):
    """Create a ceiling plane at wall height."""
    min_x, min_y, max_x, max_y = bounds
    w = max_x - min_x
    h = max_y - min_y
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2

    bpy.ops.mesh.primitive_plane_add(size=1, location=(cx, cy, wall_height))
    ceiling = bpy.context.active_object
    ceiling.name = "Ceiling"
    ceiling.scale = (w / 2, h / 2, 1)
    bpy.ops.object.transform_apply(scale=True)
    return ceiling


def build_scene(floorplan_json, cfg=None):
    """Build the full 3D scene from floorplan JSON."""
    clear_scene()
    data = read_json(floorplan_json)

    # config values
    wall_thickness = get_float(cfg, "model", "wall_thickness", 200.0) if cfg else 200.0
    wall_height = get_float(cfg, "model", "wall_height", 3000.0) if cfg else 3000.0
    floor_thickness = get_float(cfg, "model", "floor_thickness", 50.0) if cfg else 50.0

    walls = data.get("walls", [])
    openings = data.get("openings", [])
    rooms = data.get("rooms", [])

    # --- Initialize material factory ---
    mat_config = {}
    if cfg and cfg.has_section("materials"):
        for key in ["wall_color", "floor_color", "ceiling_color", "door_color", "window_glass_color"]:
            if cfg.has_option("materials", key):
                mat_config[key] = get_float_tuple(cfg, "materials", key)
    mat_factory = MaterialFactory(mat_config)

    # --- Build walls ---
    wall_objs = []
    all_x = []
    all_y = []
    for i, w in enumerate(walls):
        pts = w["points_mm"]
        name = f"Wall_{i}"
        obj = create_wall_from_polyline(pts, wall_thickness, wall_height, name=name)
        mat_factory.apply_wall_material(obj)
        wall_objs.append(obj)
        for p in pts:
            all_x.append(p[0])
            all_y.append(p[1])

    # --- Apply openings (boolean subtract + door/window geometry) ---
    dw_gen = DoorWindowGenerator(mat_factory)
    dw_gen.process_openings(openings, wall_objs, wall_thickness, wall_height)

    # --- Floor ---
    if all_x and all_y:
        bounds = (min(all_x), min(all_y), max(all_x), max(all_y))
        bw = bounds[2] - bounds[0]
        bh = bounds[3] - bounds[1]
        cx = (bounds[0] + bounds[2]) / 2
        cy = (bounds[1] + bounds[3]) / 2

        bpy.ops.mesh.primitive_plane_add(size=1, location=(cx, cy, 0))
        floor = bpy.context.active_object
        floor.name = "Floor"
        floor.scale = (bw / 2, bh / 2, 1)
        bpy.ops.object.transform_apply(scale=True)
        mat_factory.apply_floor_material(floor)

        # --- Ceiling ---
        ceiling = create_ceiling(bounds, wall_height)
        mat_factory.apply_ceiling_material(ceiling)
    else:
        bounds = (0, 0, 10000, 10000)

    # --- Procedural furniture ---
    furniture_enabled = get_bool(cfg, "furniture", "enabled", True) if cfg else True
    if furniture_enabled and rooms:
        furn_gen = FurnitureGenerator()
        furn_gen.place_furniture_in_rooms(rooms, wall_thickness)

    # --- GIS integration ---
    gis_enabled = get_bool(cfg, "gis", "enabled", False) if cfg else False
    if gis_enabled and cfg:
        api_key = get_str(cfg, "gis", "api_key", "")
        lat = get_float(cfg, "gis", "latitude", 19.033)
        lon = get_float(cfg, "gis", "longitude", 73.029)
        zoom = get_int(cfg, "gis", "zoom_level", 15)
        radius = get_int(cfg, "gis", "tile_radius", 2)

        if api_key and api_key != "YOUR_GOOGLE_API_KEY":
            gis = GISIntegrator(api_key, lat, lon, zoom, radius)
            gis.fetch_tiles()
            # try Blossom plugin first, fall back to direct API import
            gis.import_via_blossom(scene_offset=(0, 0, -floor_thickness))
        else:
            print("[GIS] No valid API key provided. Generating fallback terrain.")
            # create a simple ground plane as terrain context
            bpy.ops.mesh.primitive_plane_add(size=50000, location=(0, 0, -floor_thickness))
            terrain = bpy.context.active_object
            terrain.name = "Terrain_Ground"
            mat_factory.apply_exterior_material(terrain)

    # --- Photo-realistic lighting ---
    mat_factory.setup_photorealistic_lighting()

    # --- Camera setup ---
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    if all_x and all_y:
        cx = (min(all_x) + max(all_x)) / 2
        cy = (min(all_y) + max(all_y)) / 2
        cam.location = (cx, cy - max(bw, bh) * 1.2, wall_height * 1.5)
    else:
        cam.location = (0, -8000, 5000)
    cam.rotation_euler = (math.radians(55), 0, 0)
    bpy.context.scene.camera = cam

    print(f"[Build] Scene built: {len(wall_objs)} walls, {len(openings)} openings, "
          f"{len(rooms)} rooms")
    return True


def export_scene(output_dir="output", formats=None):
    """Export the scene in multiple formats."""
    if formats is None:
        formats = ["fbx", "gltf", "blend"]

    os.makedirs(output_dir, exist_ok=True)
    base = os.path.join(output_dir, "model")

    for fmt in formats:
        fmt = fmt.strip().lower()
        try:
            if fmt == "fbx":
                path = base + ".fbx"
                bpy.ops.export_scene.fbx(
                    filepath=path,
                    use_selection=False,
                    apply_unit_scale=True,
                    path_mode='COPY',
                    embed_textures=True,
                )
                print(f"[Export] FBX -> {path}")

            elif fmt in ("gltf", "glb"):
                path = base + ".glb"
                bpy.ops.export_scene.gltf(
                    filepath=path,
                    export_format='GLB',
                    use_selection=False,
                    export_apply=True,
                    export_materials='EXPORT',
                )
                print(f"[Export] GLTF/GLB -> {path}")

            elif fmt == "blend":
                path = base + ".blend"
                bpy.ops.wm.save_as_mainfile(filepath=path)
                print(f"[Export] Blend -> {path}")

            elif fmt == "obj":
                path = base + ".obj"
                bpy.ops.wm.obj_export(filepath=path)
                print(f"[Export] OBJ -> {path}")

        except Exception as e:
            print(f"[Export] Failed to export {fmt}: {e}")


def main():
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--")
        user_args = argv[idx + 1:]
    else:
        user_args = []

    # parse user arguments
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", help="Input floorplan JSON")
    parser.add_argument("--config", default="config.ini", help="Configuration file")
    parser.add_argument("--output_dir", default="output", help="Output directory")
    parser.add_argument("--formats", default=None, help="Comma-separated export formats")

    args = parser.parse_args(user_args)

    # load config
    cfg = None
    config_path = os.path.join(project_dir, args.config)
    if os.path.isfile(config_path):
        cfg = load_config(config_path)
    elif os.path.isfile(args.config):
        cfg = load_config(args.config)

    # determine export formats
    if args.formats:
        formats = [f.strip() for f in args.formats.split(",")]
    elif cfg:
        formats = get_list(cfg, "export", "formats")
    else:
        formats = ["fbx", "gltf", "blend"]

    # determine output directory
    output_dir = args.output_dir
    if cfg and cfg.has_option("export", "output_dir"):
        output_dir = get_str(cfg, "export", "output_dir", "output")

    # build scene and export
    build_scene(args.input_json, cfg)
    export_scene(output_dir, formats)
    print("[Done] Pipeline complete.")


if __name__ == "__main__":
    main()
