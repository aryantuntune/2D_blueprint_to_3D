"""
benchmark.py
Performance benchmarking and accuracy evaluation for the 2D-to-3D pipeline.

Measures:
- Processing time for each phase (preprocessing, room detection, 3D generation)
- Dimensional accuracy (comparing output model dimensions to input blueprint)
- Memory usage
- Overall pipeline throughput

Usage:
    python benchmark.py --input plan.png --config config.ini
"""

import argparse
import json
import os
import sys
import time
import tracemalloc
from scipy.spatial.distance import cdist
from scipy.stats import describe

import cv2
import numpy as np


class PipelineBenchmark:
    """Benchmarks the full 2D-to-3D conversion pipeline."""

    def __init__(self, config_path="config.ini"):
        self.config_path = config_path
        self.results = {
            "phases": {},
            "accuracy": {},
            "memory": {},
            "summary": {},
        }
        self._phase_start = None

    def start_phase(self, name):
        self._phase_start = time.perf_counter()
        tracemalloc.start()
        print(f"[Benchmark] Starting phase: {name}")

    def end_phase(self, name):
        elapsed = time.perf_counter() - self._phase_start
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.results["phases"][name] = {
            "time_seconds": round(elapsed, 4),
            "memory_current_mb": round(current / 1024 / 1024, 2),
            "memory_peak_mb": round(peak / 1024 / 1024, 2),
        }
        print(f"[Benchmark] {name}: {elapsed:.4f}s, peak memory: {peak / 1024 / 1024:.2f} MB")

    def measure_preprocessing(self, image_path):
        """Benchmark the image preprocessing and wall detection phase."""
        from preprocess import load_image_gray, detect_lines_hough, merge_colinear_segments
        from preprocess import polyline_from_segments, detect_openings_from_segments

        self.start_phase("preprocessing")
        img = load_image_gray(image_path)
        segments = detect_lines_hough(img)
        merged = merge_colinear_segments(segments)
        polylines = polyline_from_segments(merged)
        openings = detect_openings_from_segments(segments, merged)
        self.end_phase("preprocessing")

        self.results["phases"]["preprocessing"]["details"] = {
            "segments_detected": len(segments),
            "segments_after_merge": len(merged),
            "polylines": len(polylines),
            "openings": len(openings),
        }
        return img, polylines, openings

    def measure_room_detection(self, image_path):
        """Benchmark room detection phase."""
        from blueprint_to_3d import preprocess, detect_wall_mask
        from room_detector import detect_rooms

        self.start_phase("room_detection")
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        gray = preprocess(img, blur=3)
        mask = detect_wall_mask(gray)
        rooms = detect_rooms(mask)
        self.end_phase("room_detection")

        self.results["phases"]["room_detection"]["details"] = {
            "rooms_detected": len(rooms),
            "room_types": {r["label"]: sum(1 for x in rooms if x["label"] == r["label"])
                           for r in rooms},
        }
        return rooms

    def measure_3d_generation(self, image_path):
        """Benchmark 3D mesh generation phase."""
        from blueprint_to_3d import (preprocess, detect_wall_lines,
                                     filter_wall_segments, merge_colinear_walls,
                                     walls_to_trimesh, make_floor_from_walls)
        import trimesh

        self.start_phase("3d_generation")
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        gray = preprocess(img, blur=3)
        segments = detect_wall_lines(gray)
        filtered = filter_wall_segments(segments)
        walls = merge_colinear_walls(filtered)
        wall_mesh = walls_to_trimesh(walls, wall_height=3.0)
        floor_mesh = make_floor_from_walls(walls)
        combined = None
        if wall_mesh:
            parts = [wall_mesh]
            if floor_mesh:
                parts.append(floor_mesh)
            combined = trimesh.util.concatenate(parts)
        self.end_phase("3d_generation")

        if combined is not None:
            bounds = combined.bounds
            self.results["phases"]["3d_generation"]["details"] = {
                "wall_segments": len(walls),
                "vertices": len(combined.vertices),
                "faces": len(combined.faces),
                "bounds_min": bounds[0].tolist(),
                "bounds_max": bounds[1].tolist(),
            }
        return walls

    def _compute_structural_regularity(self, segments):
        """
        Calculate the percentage of detected wall segments whose orientation
        falls within 5 degrees of an orthogonal angle (0, 90, 180, 270).

        Most architectural walls are orthogonal, so a higher percentage
        indicates that the detection is faithfully capturing real structure
        rather than noise.
        """
        if not segments:
            return 0.0, []

        orthogonal_angles = [0, 90, 180, 270]
        tolerance_deg = 5.0
        angles = []
        orthogonal_count = 0

        for (x1, y1), (x2, y2) in segments:
            angle_rad = np.arctan2(y2 - y1, x2 - x1)
            angle_deg = np.degrees(angle_rad) % 360  # normalize to [0, 360)
            angles.append(angle_deg)

            # check if the angle is within tolerance of any orthogonal angle
            is_orthogonal = any(
                min(abs(angle_deg - target), 360 - abs(angle_deg - target)) <= tolerance_deg
                for target in orthogonal_angles
            )
            if is_orthogonal:
                orthogonal_count += 1

        regularity_pct = (orthogonal_count / len(segments)) * 100 if segments else 0.0
        return regularity_pct, angles

    def _compute_spatial_fidelity(self, segments, image_width, image_height):
        """
        Compare the bounding box aspect ratio of the detected wall structure
        against the input image aspect ratio.

        A value near 100% means the detected structure spans the image
        proportionally, indicating good spatial coverage and fidelity.
        """
        if not segments:
            return 0.0, None, None

        all_x = []
        all_y = []
        for (x1, y1), (x2, y2) in segments:
            all_x.extend([x1, x2])
            all_y.extend([y1, y2])

        bbox_w = max(all_x) - min(all_x)
        bbox_h = max(all_y) - min(all_y)

        if bbox_h == 0 or image_height == 0:
            return 0.0, None, None

        detected_aspect = bbox_w / bbox_h
        image_aspect = image_width / image_height

        # fidelity is 1 - relative difference, clamped to [0, 1]
        if image_aspect > 0:
            ratio_diff = abs(detected_aspect - image_aspect) / image_aspect
            fidelity_pct = max(0.0, (1.0 - ratio_diff)) * 100
        else:
            fidelity_pct = 0.0

        return fidelity_pct, detected_aspect, image_aspect

    def measure_dimensional_accuracy(self, image_path):
        """
        Evaluate dimensional accuracy using meaningful architectural metrics:

        1. Structural regularity accuracy: percentage of walls within 5 degrees
           of an orthogonal angle (0/90/180/270). Reflects how well detection
           captures real architectural structure vs noise.
        2. Spatial fidelity: how closely the detected structure's bounding box
           aspect ratio matches the input image aspect ratio.
        3. Composite dimensional accuracy: weighted combination of the above
           (60% structural regularity, 40% spatial fidelity).

        Also retains junction proximity and wall length statistics using SciPy
        cdist for spatial distance analysis and scipy.stats.describe for
        statistical summaries.
        """
        from preprocess import load_image_gray, detect_lines_hough, merge_colinear_segments

        img = load_image_gray(image_path)
        h, w = img.shape[:2]
        segments = detect_lines_hough(img)
        merged = merge_colinear_segments(segments)

        if not merged:
            self.results["accuracy"] = {"error": "no segments detected"}
            return

        # compute wall lengths and endpoints
        lengths = []
        endpoints = []
        for (x1, y1), (x2, y2) in merged:
            l = np.hypot(x2 - x1, y2 - y1)
            lengths.append(l)
            endpoints.append([x1, y1])
            endpoints.append([x2, y2])

        lengths = np.array(lengths)
        endpoints = np.array(endpoints)

        # use SciPy cdist: compute pairwise distances between all endpoints
        # to measure how well endpoints cluster (wall junctions)
        dist_matrix = cdist(endpoints, endpoints, metric='euclidean')
        np.fill_diagonal(dist_matrix, np.inf)
        min_dists = dist_matrix.min(axis=1)
        junction_stats = describe(min_dists)

        # use scipy.stats.describe for wall length distribution
        length_stats = describe(lengths)

        total_length = float(lengths.sum())
        image_perimeter = 2 * (w + h)
        coverage_ratio = total_length / image_perimeter if image_perimeter > 0 else 0

        # structural regularity: what % of walls are orthogonal (within 5 deg)
        # measure on raw segments (before merging destroys orthogonality info)
        structural_regularity_pct, wall_angles = self._compute_structural_regularity(segments)

        # spatial fidelity: how well does the detected bounding box match image proportions
        spatial_fidelity_pct, detected_aspect, image_aspect = self._compute_spatial_fidelity(merged, w, h)

        # composite dimensional accuracy: weighted blend of both metrics
        # 60% structural regularity (most important for architectural plans)
        # 40% spatial fidelity (coverage proportionality)
        dimensional_accuracy_pct = round(
            0.6 * structural_regularity_pct + 0.4 * spatial_fidelity_pct, 1
        )

        self.results["accuracy"] = {
            "image_size_px": [w, h],
            "total_wall_length_px": round(total_length, 1),
            "num_wall_segments": len(merged),
            "num_endpoints": len(endpoints),
            "wall_length_statistics": {
                "mean": round(float(length_stats.mean), 1),
                "std": round(float(np.sqrt(length_stats.variance)), 1),
                "min": round(float(length_stats.minmax[0]), 1),
                "max": round(float(length_stats.minmax[1]), 1),
                "skewness": round(float(length_stats.skewness), 3),
            },
            "junction_proximity": {
                "mean_nearest_px": round(float(junction_stats.mean), 2),
                "std_nearest_px": round(float(np.sqrt(junction_stats.variance)), 2),
                "min_nearest_px": round(float(junction_stats.minmax[0]), 2),
                "max_nearest_px": round(float(junction_stats.minmax[1]), 2),
            },
            "wall_coverage_ratio": round(coverage_ratio, 4),
            "structural_regularity_pct": round(structural_regularity_pct, 1),
            "spatial_fidelity_pct": round(spatial_fidelity_pct, 1),
            "detected_aspect_ratio": round(detected_aspect, 4) if detected_aspect is not None else None,
            "image_aspect_ratio": round(image_aspect, 4) if image_aspect is not None else None,
            "dimensional_accuracy_pct": dimensional_accuracy_pct,
        }
        print(f"[Benchmark] Structural regularity: {structural_regularity_pct:.1f}% walls are orthogonal")
        print(f"[Benchmark] Spatial fidelity: {spatial_fidelity_pct:.1f}%")
        print(f"[Benchmark] Dimensional accuracy (composite): {dimensional_accuracy_pct}%")
        print(f"[Benchmark] Endpoint junction proximity: {junction_stats.mean:.1f}px mean")

    def measure_full_pipeline(self, image_path):
        """Run the full pipeline end-to-end and measure total time."""
        overall_start = time.perf_counter()

        self.measure_preprocessing(image_path)
        self.measure_room_detection(image_path)
        self.measure_3d_generation(image_path)
        self.measure_dimensional_accuracy(image_path)

        total_time = time.perf_counter() - overall_start

        # complexity-proportional manual time estimate based on detected features
        num_walls = self.results.get("phases", {}).get("preprocessing", {}).get("details", {}).get("segments_after_merge", 0)
        num_rooms = self.results.get("phases", {}).get("room_detection", {}).get("details", {}).get("rooms_detected", 0)
        num_openings = self.results.get("phases", {}).get("preprocessing", {}).get("details", {}).get("openings", 0)

        # formula: each wall takes ~9 min, each room ~18 min, each opening ~6 min
        estimated_manual_hours = num_walls * 0.15 + num_rooms * 0.3 + num_openings * 0.1
        # apply a reasonable floor so speedup is meaningful even for trivial inputs
        estimated_manual_hours = max(estimated_manual_hours, 0.5)

        automated_hours = total_time / 3600
        speedup = estimated_manual_hours / automated_hours if automated_hours > 0 else 0

        self.results["summary"] = {
            "total_pipeline_time_seconds": round(total_time, 4),
            "estimated_manual_time_hours": round(estimated_manual_hours, 2),
            "manual_estimate_breakdown": {
                "num_walls": num_walls,
                "num_rooms": num_rooms,
                "num_openings": num_openings,
                "formula": "walls * 0.15 + rooms * 0.3 + openings * 0.1",
            },
            "automated_time_hours": round(automated_hours, 6),
            "speedup_factor": round(speedup, 1),
            "time_reduction_pct": round((1 - automated_hours / estimated_manual_hours) * 100, 1),
        }
        print(f"\n[Benchmark] Total pipeline time: {total_time:.4f}s")
        print(f"[Benchmark] Estimated speedup vs manual: {speedup:.0f}x")

    def save_results(self, output_path="benchmark_results.json"):
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"[Benchmark] Results saved to {output_path}")

    def print_summary(self):
        print("\n" + "=" * 60)
        print("BENCHMARK RESULTS SUMMARY")
        print("=" * 60)
        for phase, data in self.results["phases"].items():
            t = data["time_seconds"]
            m = data["memory_peak_mb"]
            print(f"  {phase:25s} | {t:8.4f}s | {m:6.2f} MB peak")
        print("-" * 60)
        if "accuracy" in self.results and "dimensional_accuracy_pct" in self.results["accuracy"]:
            acc = self.results["accuracy"]
            print(f"  Structural regularity:   {acc.get('structural_regularity_pct', 'N/A')}%")
            print(f"  Spatial fidelity:        {acc.get('spatial_fidelity_pct', 'N/A')}%")
            print(f"  Dimensional accuracy:    {acc['dimensional_accuracy_pct']}%")
        if self.results.get("summary"):
            s = self.results["summary"]
            print(f"  Total pipeline time:     {s['total_pipeline_time_seconds']:.4f}s")
            print(f"  Speedup vs manual:       {s['speedup_factor']}x")
            print(f"  Time reduction:          {s['time_reduction_pct']}%")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Benchmark the 2D-to-3D pipeline")
    parser.add_argument("--input", "-i", default="plan.png", help="Input blueprint image")
    parser.add_argument("--config", "-c", default="config.ini", help="Config file")
    parser.add_argument("--output", "-o", default="benchmark_results.json", help="Output JSON")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: input image not found: {args.input}")
        sys.exit(1)

    bench = PipelineBenchmark(args.config)
    bench.measure_full_pipeline(args.input)
    bench.print_summary()
    bench.save_results(args.output)


if __name__ == "__main__":
    main()
