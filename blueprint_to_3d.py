"""
blueprint_to_3d.py
Main pipeline: converts a 2D floorplan/blueprint into a 3D model.

Uses Hough line detection to find wall segments, then extrudes each wall
as a rectangular 3D box with proper thickness and height — producing clean
architectural 3D models with separate walls forming rooms.

Supports two modes:
  - Trimesh mode (standalone): Generates OBJ/GLB directly
  - Blender mode: Generates JSON intermediate, then invokes Blender for full
    scene with materials, furniture, GIS integration, and multi-format export.

Usage:
    python blueprint_to_3d.py --input plan.png --output model.obj --save_mask
    python blueprint_to_3d.py --input plan.png --mode full --config config.ini

Dependencies:
    pip install opencv-contrib-python numpy scipy shapely trimesh Pillow mapbox-earcut
"""

import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
import trimesh
from PIL import Image

from config_loader import load_config, get_int, get_float, get_bool, get_str
from room_detector import detect_rooms, rooms_to_json, visualize_rooms


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def preprocess(image_gray, blur=3):
    if blur > 0:
        image_gray = cv2.GaussianBlur(image_gray, (blur, blur), 0)
    return image_gray


def detect_wall_mask(image_gray, canny_low=50, canny_high=150, dilate_kernel=3, min_size=200):
    """Detect structural walls via thresholding (for room detection only)."""
    _, binary = cv2.threshold(image_gray, 180, 255, cv2.THRESH_BINARY_INV)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_kernel, dilate_kernel))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open, iterations=1)
    nb_components, output, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    mask = np.zeros_like(opened)
    for i in range(1, nb_components):
        if stats[i, cv2.CC_STAT_AREA] > min_size:
            mask[output == i] = 255
    return mask


# ---------------------------------------------------------------------------
# Wall detection via Hough lines (clean architectural wall segments)
# ---------------------------------------------------------------------------

def detect_wall_lines(image_gray, canny_low=50, canny_high=150,
                      min_line_len=40, max_gap=10):
    """
    Detect wall line segments using thresholding + morphology + Hough.

    First isolates thick dark wall lines via thresholding, then runs
    Hough on the cleaned wall-only image. This prevents detection of
    thin furniture/fixture lines.
    """
    # Step A: threshold to isolate dark wall pixels
    _, wall_binary = cv2.threshold(image_gray, 160, 255, cv2.THRESH_BINARY_INV)

    # Step B: morphological open to remove thin lines (furniture/text)
    # only thick wall strokes survive opening with a larger kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    wall_binary = cv2.morphologyEx(wall_binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # Step C: slight dilation to reconnect wall gaps
    wall_binary = cv2.dilate(wall_binary, kernel, iterations=1)

    # Step D: Canny on wall-only binary
    edges = cv2.Canny(wall_binary, canny_low, canny_high, apertureSize=3)

    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50,
                            minLineLength=min_line_len, maxLineGap=max_gap)
    segments = []
    if lines is None:
        return segments
    for l in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(int, l)
        segments.append(((x1, y1), (x2, y2)))
    return segments


def filter_wall_segments(segments, min_length=50, angle_tolerance=10):
    """
    Keep only segments that are near-horizontal or near-vertical (walls),
    and long enough. Rejects diagonal lines (furniture, text, fixtures).
    """
    filtered = []
    for (x1, y1), (x2, y2) in segments:
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_length:
            continue

        # only keep orthogonal lines (within angle_tolerance of 0/90/180)
        angle = math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1)))
        if angle <= angle_tolerance:
            # horizontal — force same y
            mid_y = (y1 + y2) // 2
            filtered.append(((x1, mid_y), (x2, mid_y)))
        elif angle >= (90 - angle_tolerance):
            # vertical — force same x
            mid_x = (x1 + x2) // 2
            filtered.append(((mid_x, y1), (mid_x, y2)))
        # else: diagonal — discard (not a wall)

    return filtered


def merge_colinear_walls(segments, ang_tol_deg=8, dist_tol=12):
    """Merge colinear and nearby wall segments into longer walls."""
    if not segments:
        return []

    used = [False] * len(segments)
    merged = []

    def seg_angle(seg):
        (x1, y1), (x2, y2) = seg
        return math.atan2(y2 - y1, x2 - x1)

    def seg_midpoint(seg):
        (x1, y1), (x2, y2) = seg
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def perpendicular_dist(point, seg):
        (x1, y1), (x2, y2) = seg
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length == 0:
            return math.hypot(point[0] - x1, point[1] - y1)
        # distance from point to line defined by seg
        return abs(dy * point[0] - dx * point[1] + x2 * y1 - y2 * x1) / length

    for i, s in enumerate(segments):
        if used[i]:
            continue
        ai = seg_angle(s)
        pts = [s[0], s[1]]
        used[i] = True

        for j, t in enumerate(segments[i + 1:], start=i + 1):
            if used[j]:
                continue
            bi = seg_angle(t)
            da = abs((ai - bi) * 180 / math.pi)
            da = min(da, 180 - da)
            if da > ang_tol_deg:
                continue

            # check perpendicular distance — segments must be on same line
            mid_t = seg_midpoint(t)
            pdist = perpendicular_dist(mid_t, s)
            if pdist > dist_tol:
                continue

            pts.extend([t[0], t[1]])
            used[j] = True

        # pick endpoints that form the longest span
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        vx = max(xs) - min(xs)
        vy = max(ys) - min(ys)
        if vx >= vy:
            pts_sorted = sorted(pts, key=lambda p: p[0])
        else:
            pts_sorted = sorted(pts, key=lambda p: p[1])
        merged.append((pts_sorted[0], pts_sorted[-1]))

    return merged


# ---------------------------------------------------------------------------
# 3D geometry from wall segments (the key improvement)
# ---------------------------------------------------------------------------

def wall_segment_to_mesh(p1, p2, wall_thickness=4.0, wall_height=3.0,
                         scale=0.01, color=(0.85, 0.83, 0.80)):
    """
    Create a 3D wall mesh from a 2D line segment.

    Each wall becomes a rectangular box with proper thickness extruded
    upward to wall_height. This produces clean architectural walls instead
    of extruded bitmap contours.
    """
    x1, y1 = p1[0] * scale, p1[1] * scale
    x2, y2 = p2[0] * scale, p2[1] * scale

    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    if length < 0.01:
        return None

    # wall center
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    # create box at origin, then rotate and translate
    half_t = wall_thickness * scale / 2

    # build 8 corners of the wall box
    # wall runs along its local X axis (length), Y is thickness, Z is height
    angle = math.atan2(dy, dx)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    hl = length / 2  # half length
    ht = half_t       # half thickness
    hh = wall_height  # full height (from 0 to wall_height)

    # 8 corners in local space, then rotated
    local_corners = [
        (-hl, -ht, 0), (hl, -ht, 0), (hl, ht, 0), (-hl, ht, 0),
        (-hl, -ht, hh), (hl, -ht, hh), (hl, ht, hh), (-hl, ht, hh),
    ]

    verts = []
    for lx, ly, lz in local_corners:
        wx = cx + lx * cos_a - ly * sin_a
        wy = cy + lx * sin_a + ly * cos_a
        verts.append([wx, wy, lz])

    verts = np.array(verts)

    faces = np.array([
        [0, 1, 2, 3],  # bottom
        [4, 7, 6, 5],  # top
        [0, 4, 5, 1],  # front
        [2, 6, 7, 3],  # back
        [0, 3, 7, 4],  # left
        [1, 5, 6, 2],  # right
    ])

    # triangulate quads
    tri_faces = []
    for f in faces:
        tri_faces.append([f[0], f[1], f[2]])
        tri_faces.append([f[0], f[2], f[3]])
    tri_faces = np.array(tri_faces)

    mesh = trimesh.Trimesh(vertices=verts, faces=tri_faces)

    # apply color
    rgba = [int(c * 255) for c in color] + [255]
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        face_colors=np.tile(rgba, (len(mesh.faces), 1))
    )

    return mesh


def walls_to_trimesh(wall_segments, wall_thickness=6.0, wall_height=3.0,
                     scale=0.01):
    """Convert all wall segments into 3D meshes."""
    meshes = []
    for p1, p2 in wall_segments:
        mesh = wall_segment_to_mesh(
            p1, p2,
            wall_thickness=wall_thickness,
            wall_height=wall_height,
            scale=scale,
            color=(0.85, 0.83, 0.80)
        )
        if mesh is not None:
            meshes.append(mesh)

    if not meshes:
        return None
    return trimesh.util.concatenate(meshes)


def make_floor_from_walls(wall_segments, floor_thickness=0.05, scale=0.01):
    """Create a floor plane covering the bounding box of all walls."""
    all_x = []
    all_y = []
    for (x1, y1), (x2, y2) in wall_segments:
        all_x.extend([x1 * scale, x2 * scale])
        all_y.extend([y1 * scale, y2 * scale])

    if not all_x:
        return None

    minx, maxx = min(all_x), max(all_x)
    miny, maxy = min(all_y), max(all_y)
    pad = 0.1  # small padding

    floor = trimesh.creation.box(
        extents=[maxx - minx + pad, maxy - miny + pad, floor_thickness],
        transform=trimesh.transformations.translation_matrix([
            (minx + maxx) / 2, (miny + maxy) / 2, -floor_thickness / 2
        ])
    )

    # brown wood color
    rgba = [140, 89, 46, 255]
    floor.visual = trimesh.visual.ColorVisuals(
        mesh=floor,
        face_colors=np.tile(rgba, (len(floor.faces), 1))
    )
    return floor


# ---------------------------------------------------------------------------
# Legacy mask-based functions (kept for room detection)
# ---------------------------------------------------------------------------

def contours_to_polygons(mask, simplify_tolerance=1.5, min_area=50):
    """Extract polygons from wall mask (used for room detection, not 3D)."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    if hierarchy is None:
        return None
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        coords = [(float(p[0][0]), float(p[0][1])) for p in cnt]
        if len(coords) < 4:
            continue
        try:
            poly = Polygon(coords).simplify(simplify_tolerance)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_valid and poly.area > min_area:
                polys.append(poly)
        except Exception:
            continue
    if not polys:
        return None
    result = []
    for poly in polys:
        merged = False
        for j, existing in enumerate(result):
            if poly.intersects(existing) and poly.intersection(existing).area > min_area * 0.5:
                result[j] = poly.union(existing)
                merged = True
                break
        if not merged:
            result.append(poly)
    final = []
    for geom in result:
        if isinstance(geom, MultiPolygon):
            final.extend(list(geom.geoms))
        elif isinstance(geom, Polygon) and geom.area > min_area:
            final.append(geom)
    return final if final else None


def export_mesh(mesh, out_path):
    name_lower = out_path.lower()
    if name_lower.endswith('.obj'):
        mesh.export(out_path)
    elif name_lower.endswith('.glb') or name_lower.endswith('.gltf'):
        mesh.export(out_path)
    else:
        mesh.export(out_path + '.obj')


def visualize_mask(mask, save_path=None):
    img = Image.fromarray(mask)
    if save_path:
        img.save(save_path)


def visualize_walls(image_gray, wall_segments, save_path=None):
    """Draw detected wall segments on the image for debugging."""
    vis = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
    for (x1, y1), (x2, y2) in wall_segments:
        cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
    if save_path:
        cv2.imwrite(save_path, vis)
    return vis


# ---------------------------------------------------------------------------
# Trimesh mode: standalone 3D generation (no Blender needed)
# ---------------------------------------------------------------------------

def run_trimesh_mode(args, cfg=None):
    """
    Standalone 3D generation using Hough line-based wall detection.
    Produces clean architectural walls (not extruded bitmap).
    """
    canny_low = get_int(cfg, "wall_detection", "canny_low", 50) if cfg else 50
    canny_high = get_int(cfg, "wall_detection", "canny_high", 150) if cfg else 150
    min_line_len = get_int(cfg, "wall_detection", "min_line_len", 40) if cfg else 40
    max_gap = get_int(cfg, "wall_detection", "max_gap", 10) if cfg else 10
    blur = get_int(cfg, "wall_detection", "blur", 3) if cfg else 3

    # ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    img = cv2.imread(args.input)
    if img is None:
        raise FileNotFoundError(f"Could not open input image: {args.input}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = preprocess(gray, blur=blur)

    # Step 1: Detect wall lines via Hough Transform
    print("[Step 1] Detecting wall segments...")
    raw_segments = detect_wall_lines(gray, canny_low, canny_high,
                                     min_line_len, max_gap)
    print(f"  Raw Hough segments: {len(raw_segments)}")

    # Step 2: Filter — keep only orthogonal segments (reject diagonal furniture/text)
    filtered = filter_wall_segments(raw_segments, min_length=max(min_line_len, 50))
    print(f"  After filtering (orthogonal only): {len(filtered)}")

    # Step 3: Merge colinear segments into clean walls
    walls = merge_colinear_walls(filtered)
    # Post-merge filter: remove short merged walls (likely not real walls)
    walls = [(p1, p2) for p1, p2 in walls if math.hypot(p2[0]-p1[0], p2[1]-p1[1]) >= 60]
    print(f"  After merging: {len(walls)} wall segments")

    if not walls:
        print("No wall segments found. Try adjusting parameters.")
        return

    if args.save_mask:
        # save wall detection visualization
        vis_path = os.path.splitext(args.output)[0] + '_walls.png'
        visualize_walls(gray, walls, vis_path)
        print(f"  Saved wall visualization to {vis_path}")

        # also save wall mask for room detection
        mask = detect_wall_mask(gray)
        mask_path = os.path.splitext(args.output)[0] + '_mask.png'
        visualize_mask(mask, save_path=mask_path)
        print(f"  Saved mask to {mask_path}")

    # Step 4: Room detection (from mask)
    mask = detect_wall_mask(gray)
    rooms = detect_rooms(mask)
    if rooms:
        print(f"[Step 2] Detected {len(rooms)} rooms: {[r['label'] for r in rooms]}")
        if args.save_mask:
            vis_path = os.path.splitext(args.output)[0] + '_rooms.png'
            gray_img = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
            visualize_rooms(gray_img, rooms, vis_path)

    # Step 5: Generate 3D model from wall segments
    print("[Step 3] Generating 3D model...")
    wall_thickness = 12.0  # pixels — thicker for visible 3D walls
    wall_mesh = walls_to_trimesh(
        walls,
        wall_thickness=wall_thickness,
        wall_height=args.wall_height,
        scale=args.scale
    )
    floor_mesh = make_floor_from_walls(walls, scale=args.scale)

    if wall_mesh is None:
        print("Failed to create wall meshes.")
        return

    parts = [wall_mesh]
    if floor_mesh is not None:
        parts.append(floor_mesh)

    combined = trimesh.util.concatenate(parts)
    export_mesh(combined, args.output)
    print(f"  Vertices: {len(combined.vertices)}, Faces: {len(combined.faces)}")
    print(f"  Exported to {args.output}")

    # also export GLB for VR viewer
    glb_path = os.path.splitext(args.output)[0] + '.glb'
    if not args.output.lower().endswith('.glb'):
        combined.export(glb_path)
        print(f"  Exported GLB to {glb_path}")

    # generate VR/WebGL viewer
    from vr_viewer import generate_viewer
    viewer_path = os.path.join(os.path.dirname(args.output) or ".", "viewer.html")
    generate_viewer(glb_path, viewer_path)
    print(f"  VR viewer at {viewer_path}")


# ---------------------------------------------------------------------------
# Full mode: preprocess → JSON → Blender
# ---------------------------------------------------------------------------

def run_full_mode(args, cfg=None):
    """Full pipeline: preprocess → JSON → Blender build with all features."""
    input_img = args.input
    json_path = os.path.splitext(args.output)[0] + "_floorplan.json"
    config_path = args.config

    # Step 1: Run preprocessing to generate JSON
    print("[Pipeline] Phase 1: Preprocessing blueprint...")
    preprocess_cmd = [
        sys.executable, "preprocess.py",
        input_img, json_path,
        "--config", config_path,
        "--save_rooms_vis",
    ]
    result = subprocess.run(preprocess_cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"[Pipeline] Preprocessing failed:\n{result.stderr}")
        return

    # Step 2: Invoke Blender for full 3D build
    print("[Pipeline] Phase 2: Building 3D scene in Blender...")
    blender_exe = args.blender_path or "blender"
    output_dir = get_str(cfg, "export", "output_dir", "output") if cfg else "output"

    blender_cmd = [
        blender_exe, "--background", "--python", "blender_build.py",
        "--", json_path,
        "--config", config_path,
        "--output_dir", output_dir,
    ]
    print(f"[Pipeline] Running: {' '.join(blender_cmd)}")
    result = subprocess.run(blender_cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"[Pipeline] Blender build failed:\n{result.stderr}")
        return

    # Step 3: Generate VR/WebGL viewer
    glb_path = os.path.join(output_dir, "model.glb")
    if os.path.exists(glb_path):
        print("[Pipeline] Phase 3: Generating VR/WebGL viewer...")
        from vr_viewer import generate_viewer
        viewer_path = os.path.join(output_dir, "viewer.html")
        generate_viewer(glb_path, viewer_path)
        print(f"[Pipeline] VR viewer at {viewer_path}")

    # Step 4: Run benchmark if enabled
    bench_enabled = get_bool(cfg, "benchmark", "enabled", False) if cfg else False
    if bench_enabled:
        print("[Pipeline] Phase 4: Running benchmark...")
        bench_cmd = [sys.executable, "benchmark.py", "--input", input_img, "--config", config_path]
        subprocess.run(bench_cmd)

    # create output manifest
    _write_manifest(output_dir, input_img, json_path, config_path)
    print("[Pipeline] All phases complete.")


def _write_manifest(output_dir, input_img, json_path, config_path):
    """Write a manifest file documenting all outputs."""
    import datetime
    manifest = {
        "generated_at": datetime.datetime.now().isoformat(),
        "input_image": os.path.abspath(input_img),
        "floorplan_json": os.path.abspath(json_path),
        "config": os.path.abspath(config_path),
        "outputs": {},
    }
    for f in os.listdir(output_dir):
        fpath = os.path.join(output_dir, f)
        if os.path.isfile(fpath):
            manifest["outputs"][f] = {
                "path": os.path.abspath(fpath),
                "size_bytes": os.path.getsize(fpath),
            }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"[Pipeline] Manifest written to {manifest_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert 2D architectural blueprints to 3D models"
    )
    parser.add_argument('--input', '-i', required=True, help='Input blueprint image path')
    parser.add_argument('--output', '-o', default='model.obj', help='Output 3D model path')
    parser.add_argument('--mode', choices=['trimesh', 'full'], default='trimesh',
                        help='Pipeline mode: trimesh (standalone) or full (with Blender)')
    parser.add_argument('--config', '-c', default='config.ini', help='Configuration file')
    parser.add_argument('--wall_height', type=float, default=3.0, help='Wall height (meters, trimesh mode)')
    parser.add_argument('--scale', type=float, default=0.01, help='Scale factor (trimesh mode)')
    parser.add_argument('--save_mask', action='store_true', help='Save detected wall mask')
    parser.add_argument('--blender_path', default=None, help='Path to Blender executable')
    parser.add_argument('--serve', action='store_true', help='Start VR viewer server after export')
    parser.add_argument('--port', type=int, default=8080, help='VR viewer server port')
    args = parser.parse_args()

    # load config
    cfg = None
    if os.path.isfile(args.config):
        cfg = load_config(args.config)

    if args.mode == 'full':
        run_full_mode(args, cfg)
    else:
        run_trimesh_mode(args, cfg)

    # optionally start VR viewer server
    if args.serve:
        from vr_viewer import serve_viewer
        serve_dir = os.path.dirname(args.output) or "."
        serve_viewer(serve_dir, args.port)


if __name__ == '__main__':
    main()
