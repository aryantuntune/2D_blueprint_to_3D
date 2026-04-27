"""
preprocess.py
Preprocesses a 2D architectural blueprint image, detecting walls, openings,
and rooms. Supports both clean CAD drawings and hand-drawn/scanned blueprints
via adaptive thresholding and denoising. Uses SciPy for spatial clustering
of endpoints.

Outputs a JSON file describing the floorplan structure.

Usage:
    python preprocess.py input.png out.json [--config config.ini]
    python preprocess.py sketch.jpg out.json --hand_drawn
"""
from __future__ import annotations
import argparse, json, math, os
import numpy as np
import cv2
from scipy.spatial import KDTree
from scipy.ndimage import median_filter, gaussian_filter

from room_detector import detect_rooms, rooms_to_json, visualize_rooms
from config_loader import load_config, get_int, get_float, get_bool

# defaults
DEFAULT_DPI = 300
PIXEL_TO_MM = 25.4 / DEFAULT_DPI


def load_image_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def preprocess_hand_drawn(img):
    """
    Enhanced preprocessing for hand-drawn or scanned blueprints.
    Uses adaptive thresholding, denoising, and morphological cleanup.
    """
    # denoise using scipy median filter
    denoised = median_filter(img, size=3).astype(np.uint8)

    # CLAHE for contrast enhancement on uneven lighting
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # adaptive thresholding handles uneven lighting in scans
    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 21, 10
    )

    # morphological cleanup: close small gaps, remove specks
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # thin lines using skeletonization approximation
    thinned = cv2.ximgproc.thinning(cleaned) if hasattr(cv2, 'ximgproc') else cleaned

    return thinned


def preprocess_clean(img, blur=3):
    """Standard preprocessing for clean CAD-style blueprints."""
    if blur > 0:
        img = cv2.GaussianBlur(img, (blur, blur), 0)
    return img


def auto_detect_input_type(img):
    """
    Detect whether the input is a clean CAD drawing or a hand-drawn sketch.
    Uses edge density and noise level as heuristics.
    """
    # compute edge density
    edges = cv2.Canny(img, 50, 150)
    edge_ratio = np.count_nonzero(edges) / edges.size

    # compute local variance as noise proxy (scipy gaussian_filter)
    img_float = img.astype(np.float64)
    local_mean = gaussian_filter(img_float, sigma=5)
    local_var = gaussian_filter((img_float - local_mean) ** 2, sigma=5)
    avg_variance = np.mean(local_var)

    # hand-drawn: lower edge density, higher noise variance
    # clean CAD: higher edge density, lower noise
    is_hand_drawn = edge_ratio < 0.05 and avg_variance > 200

    return "hand_drawn" if is_hand_drawn else "clean"


def detect_lines_hough(img, canny_thresh1=50, canny_thresh2=150, min_line_len=40, max_gap=10):
    edges = cv2.Canny(img, canny_thresh1, canny_thresh2, apertureSize=3)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50,
                            minLineLength=min_line_len, maxLineGap=max_gap)
    segments = []
    if lines is None:
        return segments
    for l in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(int, l)
        segments.append(((x1, y1), (x2, y2)))
    return segments


def merge_colinear_segments(segments, ang_tol_deg=5, dist_tol=10):
    used = [False] * len(segments)
    merged = []

    def angle(seg):
        (x1, y1), (x2, y2) = seg
        return math.atan2(y2 - y1, x2 - x1)

    for i, s in enumerate(segments):
        if used[i]:
            continue
        (a1, a2) = s
        ai = angle(s)
        pts = [a1, a2]
        used[i] = True
        for j, t in enumerate(segments[i + 1:], start=i + 1):
            if used[j]:
                continue
            bi = angle(t)
            da = abs((ai - bi) * 180 / math.pi)
            da = min(da, 180 - da)
            if da <= ang_tol_deg:
                pts.extend([t[0], t[1]])
                used[j] = True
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


def snap_points_scipy(points, snap_tol=10):
    """
    Cluster nearby points using SciPy KDTree for efficient spatial queries.
    Replaces the naive O(n^2) approach with O(n log n) nearest-neighbor search.
    """
    if not points:
        return {}

    pts_array = np.array(points, dtype=np.float64)
    tree = KDTree(pts_array)

    # find all pairs within snap_tol
    clusters = []
    visited = set()

    for i in range(len(pts_array)):
        if i in visited:
            continue
        # query all neighbors within snap_tol
        neighbors = tree.query_ball_point(pts_array[i], snap_tol)
        cluster = []
        for n in neighbors:
            if n not in visited:
                visited.add(n)
                cluster.append(n)
        if cluster:
            clusters.append(cluster)

    mapping = {}
    for cluster_indices in clusters:
        cluster_pts = pts_array[cluster_indices]
        centroid = cluster_pts.mean(axis=0)
        for idx in cluster_indices:
            mapping[points[idx]] = (float(centroid[0]), float(centroid[1]))

    return mapping


def polyline_from_segments(segments, snap_tol=10):
    pts = [p for seg in segments for p in seg]
    mapping = snap_points_scipy(pts, snap_tol=snap_tol)
    adj = {}

    def key_of(p):
        return tuple(map(float, mapping.get(p, p)))

    for a, b in segments:
        ka = key_of(a)
        kb = key_of(b)
        adj.setdefault(ka, set()).add(kb)
        adj.setdefault(kb, set()).add(ka)

    polylines = []
    visited_edges = set()
    for start in adj:
        for neigh in list(adj[start]):
            edge = (start, neigh) if start < neigh else (neigh, start)
            if edge in visited_edges:
                continue
            line = [start, neigh]
            visited_edges.add(edge)
            cur = neigh
            prev = start
            while True:
                nexts = [n for n in adj[cur] if n != prev]
                if not nexts:
                    break
                nx = nexts[0]
                edge = (cur, nx) if cur < nx else (nx, cur)
                if edge in visited_edges:
                    break
                line.append(nx)
                visited_edges.add(edge)
                prev, cur = cur, nx
            polylines.append(line)

    polylines_num = [[[float(x), float(y)] for (x, y) in pl] for pl in polylines if len(pl) >= 2]
    return polylines_num


def detect_openings_from_segments(segments, wall_segments, gap_thresh=40,
                                   min_opening_len=60, max_dist=15):
    """
    Detect openings (doors/windows) from line segments.

    Only segments whose midpoint is within ``max_dist`` pixels of at least one
    wall-segment endpoint are kept.  This eliminates the vast majority of
    false positives that arise from short decorative or interior-detail lines
    that happen to fall in the 60-200 px length range.

    Parameters
    ----------
    segments : list of ((x1,y1),(x2,y2))
        All raw Hough segments (candidate pool).
    wall_segments : list of ((x1,y1),(x2,y2))
        Merged wall segments used as the spatial reference.
    gap_thresh : int
        (unused legacy param, kept for backward compat)
    min_opening_len : int
        Minimum segment length (px) to be considered an opening.
    max_dist : float
        Maximum distance (px) from the candidate midpoint to the nearest
        wall endpoint for the candidate to be accepted.
    """
    # Build a KDTree from all wall-segment endpoints for fast proximity queries
    wall_endpoints = []
    for wa, wb in wall_segments:
        wall_endpoints.append(wa)
        wall_endpoints.append(wb)

    if not wall_endpoints:
        return []

    wall_pts = np.array(wall_endpoints, dtype=np.float64)
    wall_tree = KDTree(wall_pts)

    openings = []
    for a, b in segments:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if not (min_opening_len <= length <= 200):
            continue

        mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)

        # Proximity check: midpoint must be near a wall endpoint
        dist, _ = wall_tree.query(np.array(mid))
        if dist > max_dist:
            continue

        angle = math.atan2(dy, dx)
        openings.append({
            "center_px": [mid[0], mid[1]],
            "length_px": length,
            "angle_rad": angle,
            "type": "door" if length < 120 else "window"
        })
    return openings


def detect_wall_mask(image_gray, canny_low=50, canny_high=150, dilate_kernel=5, min_size=200):
    """Detect walls using Canny + dilation (used for room detection)."""
    edges = cv2.Canny(image_gray, canny_low, canny_high)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_kernel, dilate_kernel))
    walls = cv2.dilate(edges, kernel, iterations=1)
    nb_components, output, stats, centroids = cv2.connectedComponentsWithStats(walls, connectivity=8)
    mask = np.zeros_like(walls)
    for i in range(1, nb_components):
        if stats[i, cv2.CC_STAT_AREA] > min_size:
            mask[output == i] = 255
    return mask


def px_to_mm(pt, scale_mm_per_px):
    return [pt[0] * scale_mm_per_px, pt[1] * scale_mm_per_px]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Floorplan image (PNG/JPG)")
    parser.add_argument("outjson", help="Output JSON path")
    parser.add_argument("--config", default="config.ini", help="Configuration file")
    parser.add_argument("--dpi", type=int, default=None, help="Override DPI")
    parser.add_argument("--min_line_len", type=int, default=None)
    parser.add_argument("--hand_drawn", action="store_true",
                        help="Force hand-drawn preprocessing mode")
    parser.add_argument("--auto_detect", action="store_true", default=True,
                        help="Auto-detect input type (clean vs hand-drawn)")
    parser.add_argument("--save_rooms_vis", action="store_true",
                        help="Save room detection visualization")
    args = parser.parse_args()

    # load configuration
    cfg = None
    if os.path.isfile(args.config):
        cfg = load_config(args.config)

    dpi = args.dpi or (get_int(cfg, "blueprint", "dpi", 300) if cfg else DEFAULT_DPI)
    min_line_len = args.min_line_len or (get_int(cfg, "wall_detection", "min_line_len", 40) if cfg else 40)
    canny_low = get_int(cfg, "wall_detection", "canny_low", 50) if cfg else 50
    canny_high = get_int(cfg, "wall_detection", "canny_high", 150) if cfg else 150
    dilate_kernel = get_int(cfg, "wall_detection", "dilate_kernel", 5) if cfg else 5
    min_size = get_int(cfg, "wall_detection", "min_size", 150) if cfg else 150
    max_gap = get_int(cfg, "wall_detection", "max_gap", 10) if cfg else 10
    min_room_area = get_int(cfg, "room_detection", "min_room_area", 5000) if cfg else 5000
    morph_kernel = get_int(cfg, "room_detection", "morph_kernel", 5) if cfg else 5

    # load image
    img = load_image_gray(args.input)
    scale_mm_per_px = 25.4 / dpi

    # auto-detect or force input type
    if args.hand_drawn:
        input_type = "hand_drawn"
    elif args.auto_detect:
        input_type = auto_detect_input_type(img)
    else:
        input_type = "clean"

    print(f"[Preprocess] Input type detected: {input_type}")

    # apply appropriate preprocessing
    if input_type == "hand_drawn":
        processed = preprocess_hand_drawn(img)
        # for hand-drawn, use the binary image directly for line detection
        # adjust parameters for noisier input
        min_line_len = max(min_line_len - 10, 20)
        max_gap = max_gap + 10
        segments = detect_lines_hough(processed, canny_low, canny_high,
                                      min_line_len=min_line_len, max_gap=max_gap)
    else:
        processed = preprocess_clean(img, blur=3)
        segments = detect_lines_hough(processed, canny_low, canny_high,
                                      min_line_len=min_line_len, max_gap=max_gap)

    if not segments:
        print("No line segments found. Try --hand_drawn flag or adjusting parameters.")

    merged = merge_colinear_segments(segments)
    polylines = polyline_from_segments(merged, snap_tol=8)
    openings = detect_openings_from_segments(segments, merged)

    # Phase 2: detect rooms
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    wall_mask = detect_wall_mask(blurred, canny_low, canny_high, dilate_kernel, min_size)
    rooms = detect_rooms(wall_mask, min_area=min_room_area, morph_kernel=morph_kernel)
    rooms_json = rooms_to_json(rooms, scale_mm_per_px)

    if args.save_rooms_vis:
        vis_path = os.path.splitext(args.outjson)[0] + "_rooms.png"
        visualize_rooms(img, rooms, vis_path)
        print(f"Saved room visualization to {vis_path}")

    # Build output
    out = {
        "metadata": {
            "source": os.path.basename(args.input),
            "dpi": dpi,
            "scale_mm_per_px": scale_mm_per_px,
            "image_width_px": int(img.shape[1]),
            "image_height_px": int(img.shape[0]),
            "input_type": input_type,
        },
        "walls": [],
        "openings": [],
        "rooms": rooms_json,
    }

    for pl in polylines:
        out["walls"].append({
            "points_px": pl,
            "points_mm": [px_to_mm(pt, scale_mm_per_px) for pt in pl],
        })

    for op in openings:
        out["openings"].append({
            "center_px": op["center_px"],
            "center_mm": px_to_mm(op["center_px"], scale_mm_per_px),
            "length_px": op["length_px"],
            "length_mm": op["length_px"] * scale_mm_per_px,
            "angle_rad": op["angle_rad"],
            "type": op["type"],
            "height_mm": 2100 if op["type"] == "door" else 1200,
        })

    with open(args.outjson, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Wrote {args.outjson} with {len(out['walls'])} walls, "
          f"{len(out['openings'])} openings, {len(out['rooms'])} rooms.")


if __name__ == "__main__":
    main()
