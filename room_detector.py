"""
room_detector.py
Detects enclosed rooms from a wall mask using flood-fill connected components.

Given a binary wall mask (white = wall, black = background), this module
inverts it and finds enclosed regions that represent rooms. Each room is
returned as a polygon with centroid, area, and bounding box.

Usage:
    from room_detector import detect_rooms
    rooms = detect_rooms(wall_mask, min_area=5000)
"""

import cv2
import numpy as np
from shapely.geometry import Polygon


def detect_rooms(wall_mask, min_area=5000, morph_kernel=5):
    """
    Detect rooms as enclosed regions in the inverse of the wall mask.

    Args:
        wall_mask: Binary image (255=wall, 0=space)
        min_area: Minimum pixel area to consider as a room
        morph_kernel: Kernel size for morphological closing

    Returns:
        List of dicts with keys: polygon, contour, centroid, area, bbox, label
    """
    inverted = cv2.bitwise_not(wall_mask)

    # close small gaps in walls so rooms are properly enclosed
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    closed = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel)

    # find connected components (each component is a potential room)
    nb_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        closed, connectivity=4
    )

    rooms = []
    h, w = wall_mask.shape[:2]
    image_area = h * w

    for i in range(1, nb_labels):  # skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]

        # filter: too small or too large (background)
        if area < min_area or area > image_area * 0.8:
            continue

        # extract contour of this component
        component_mask = (labels == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        cnt = max(contours, key=cv2.contourArea)
        if len(cnt) < 4:
            continue

        coords = [(float(p[0][0]), float(p[0][1])) for p in cnt]
        try:
            poly = Polygon(coords).simplify(2.0)
            if not poly.is_valid or poly.area < min_area:
                continue
        except Exception:
            continue

        cx, cy = centroids[i]
        bx = stats[i, cv2.CC_STAT_LEFT]
        by = stats[i, cv2.CC_STAT_TOP]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]

        room_label = classify_room(bw, bh, area)

        rooms.append({
            "polygon": poly,
            "contour": cnt,
            "centroid": (float(cx), float(cy)),
            "area": float(area),
            "bbox": (bx, by, bw, bh),
            "width": bw,
            "height": bh,
            "label": room_label,
            "id": i,
        })

    return rooms


def classify_room(width, height, area):
    """
    Heuristic room classification based on size and aspect ratio.
    """
    aspect = max(width, height) / max(min(width, height), 1)

    if area < 15000:
        if aspect > 2.0:
            return "corridor"
        return "bathroom"
    elif area < 40000:
        if aspect > 2.5:
            return "corridor"
        if aspect < 1.3:
            return "kitchen"
        return "bedroom"
    elif area < 80000:
        return "living_room"
    else:
        if aspect > 1.8:
            return "hall"
        return "living_room"


def rooms_to_json(rooms, scale_mm_per_px=1.0):
    """Convert detected rooms to a JSON-serializable list."""
    out = []
    for r in rooms:
        cx, cy = float(r["centroid"][0]), float(r["centroid"][1])
        bx, by, bw, bh = [int(v) for v in r["bbox"]]
        out.append({
            "label": r["label"],
            "centroid_px": [cx, cy],
            "centroid_mm": [cx * scale_mm_per_px, cy * scale_mm_per_px],
            "area_px": float(r["area"]),
            "area_mm2": float(r["area"]) * (scale_mm_per_px ** 2),
            "bbox_px": [bx, by, bw, bh],
            "bbox_mm": [
                bx * scale_mm_per_px, by * scale_mm_per_px,
                bw * scale_mm_per_px, bh * scale_mm_per_px,
            ],
            "width_mm": float(bw) * scale_mm_per_px,
            "height_mm": float(bh) * scale_mm_per_px,
        })
    return out


def visualize_rooms(image, rooms, output_path=None):
    """Draw detected rooms on the image with labels and colors."""
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()

    colors = {
        "bathroom": (255, 180, 0),
        "bedroom": (0, 200, 100),
        "living_room": (0, 100, 255),
        "kitchen": (0, 200, 255),
        "corridor": (200, 200, 0),
        "hall": (200, 100, 200),
    }

    for room in rooms:
        color = colors.get(room["label"], (180, 180, 180))
        cv2.drawContours(vis, [room["contour"]], -1, color, 2)
        cx, cy = int(room["centroid"][0]), int(room["centroid"][1])
        label = f"{room['label']} ({room['area']:.0f}px)"
        cv2.putText(vis, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    if output_path:
        cv2.imwrite(output_path, vis)
    return vis
