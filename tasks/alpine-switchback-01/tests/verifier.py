#!/usr/bin/env python3
"""
SpatialAuditBench — 0-LLM Four-Dimensional Deterministic Verifier (alpine-switchback-01)

Every assertion maps 1-to-1 to SPEC-01 .. SPEC-14 in instruction.md (zero unstated rules).
Implements Two-Speed Replay: fast CPU geometric verification on all scenarios +
lightweight offscreen rendering & pixel/frustum audit on key scenarios.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Canonical 1-to-1 SPEC Registry (audited by test_spec_mapping.py against instruction.md)
SPEC_IDS = [f"SPEC-{i:02d}" for i in range(1, 15)]


class DEM:
    """Fast bilinear DEM interpolator."""

    def __init__(self, dem_dir: str):
        npz = np.load(os.path.join(dem_dir, "dem.npz"))
        self.z = npz["z"].astype(np.float64)  # (ny, nx)
        self.x = npz["x"].astype(np.float64)
        self.y = npz["y"].astype(np.float64)
        with open(os.path.join(dem_dir, "dem_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.res = float(meta["resolution_m"])
        self.width_m = float(meta["width_m"])
        self.height_m = float(meta["height_m"])
        self.ny, self.nx = self.z.shape

    def in_bounds(self, x: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> bool:
        return bool(
            np.all(x >= -eps)
            and np.all(x <= self.width_m + eps)
            and np.all(y >= -eps)
            and np.all(y <= self.height_m + eps)
        )

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        fx = np.clip(x_arr / self.res, 0.0, self.nx - 1.000001)
        fy = np.clip(y_arr / self.res, 0.0, self.ny - 1.000001)
        ix = np.floor(fx).astype(np.int64)
        iy = np.floor(fy).astype(np.int64)
        dx = fx - ix
        dy = fy - iy
        z00 = self.z[iy, ix]
        z10 = self.z[iy, ix + 1]
        z01 = self.z[iy + 1, ix]
        z11 = self.z[iy + 1, ix + 1]
        return (
            z00 * (1.0 - dx) * (1.0 - dy)
            + z10 * dx * (1.0 - dy)
            + z01 * (1.0 - dx) * dy
            + z11 * dx * dy
        )


def point_to_segments_dist(px: float, py: float, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Euclidean distance from point (px, py) to each 2D segment p0[i] -> p1[i]."""
    v = p1 - p0
    w = np.array([px, py], dtype=np.float64) - p0
    seg_len2 = np.sum(v * v, axis=1)
    t = np.where(seg_len2 > 1e-12, np.sum(w * v, axis=1) / np.maximum(seg_len2, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = p0 + t[:, None] * v
    return np.hypot(proj[:, 0] - px, proj[:, 1] - py)


def segments_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> bool:
    """Proper 2D segment intersection check."""
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(a1, a2, b1)
    d2 = cross(a1, a2, b2)
    d3 = cross(b1, b2, a1)
    d4 = cross(b1, b2, a2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def resample_polyline(pts3d: np.ndarray, step_m: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly resample 3D polyline by horizontal arc length."""
    xy = pts3d[:, :2]
    seg_ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
    total_s = float(cum_s[-1])
    if total_s < 1e-6:
        return pts3d[:1].copy(), np.array([0.0])
    n_steps = max(2, int(round(total_s / step_m)) + 1)
    s_new = np.linspace(0.0, total_s, n_steps)
    out = np.column_stack([
        np.interp(s_new, cum_s, pts3d[:, 0]),
        np.interp(s_new, cum_s, pts3d[:, 1]),
        np.interp(s_new, cum_s, pts3d[:, 2]),
    ])
    return out, s_new


def compute_min_radius(resampled_xy: np.ndarray) -> Tuple[float, int]:
    """Minimum circumcircle radius across consecutive triples with turning angle > 1 deg."""
    min_r = float("inf")
    min_idx = 0
    for i in range(1, len(resampled_xy) - 1):
        a = resampled_xy[i - 1]
        b = resampled_xy[i]
        c = resampled_xy[i + 1]
        v1 = b - a
        v2 = c - b
        l1 = float(np.hypot(v1[0], v1[1]))
        l2 = float(np.hypot(v2[0], v2[1]))
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_ang = np.clip(float(np.dot(v1, v2)) / (l1 * l2), -1.0, 1.0)
        ang_deg = math.degrees(math.acos(cos_ang))
        if ang_deg <= 1.0:
            continue
        # Circumradius R = (ab * bc * ca) / (4 * Area)
        l3 = float(np.hypot(c[0] - a[0], c[1] - a[1]))
        area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area2 < 1e-9:
            continue
        r = (l1 * l2 * l3) / (2.0 * area2)
        if r < min_r:
            min_r = r
            min_idx = i
    if math.isinf(min_r):
        min_r = 9999.0
    return min_r, min_idx


def evaluate_geometry(dem: DEM, scenario: Dict[str, Any], waypoints: List[List[float]]) -> Dict[str, Any]:
    """Independently compute all D1 (SPEC-01..07) checks, D2 earthwork, and Top-3 risk points."""
    checks: Dict[str, Dict[str, Any]] = {}
    if not isinstance(waypoints, list) or len(waypoints) < 3:
        for sid in [f"SPEC-{i:02d}" for i in range(1, 8)]:
            checks[sid] = {"passed": False, "detail": "Missing or fewer than 3 waypoints"}
        return {"checks": checks, "d1_pass": False, "metrics": {}, "risk_points": {}}

    pts = np.asarray(waypoints, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        for sid in [f"SPEC-{i:02d}" for i in range(1, 8)]:
            checks[sid] = {"passed": False, "detail": "Malformed or non-finite waypoint array"}
        return {"checks": checks, "d1_pass": False, "metrics": {}, "risk_points": {}}

    c = scenario["constraints"]
    road_w = float(scenario["road_width_m"])
    half_w = road_w / 2.0
    start_xy = np.asarray(scenario["start_xy"], dtype=np.float64)
    end_xy = np.asarray(scenario["end_xy"], dtype=np.float64)

    # Resample at 5m for cross-section, radius, earthwork
    resamp, s_resamp = resample_polyline(pts, step_m=5.0)
    tangents = np.gradient(resamp[:, :2], axis=0)
    t_norm = np.maximum(np.hypot(tangents[:, 0], tangents[:, 1]), 1e-9)
    normals = np.column_stack([-tangents[:, 1] / t_norm, tangents[:, 0] / t_norm])
    offsets = np.linspace(-half_w, half_w, 15)

    # Full-width coordinates (N_stations, 15)
    sec_x = resamp[:, 0:1] + normals[:, 0:1] * offsets[None, :]
    sec_y = resamp[:, 1:2] + normals[:, 1:2] * offsets[None, :]

    # SPEC-01: Endpoints & DEM bounds
    z_start_dem = float(dem.sample(start_xy[0], start_xy[1]))
    z_end_dem = float(dem.sample(end_xy[0], end_xy[1]))
    start_xy_err = float(np.hypot(pts[0, 0] - start_xy[0], pts[0, 1] - start_xy[1]))
    end_xy_err = float(np.hypot(pts[-1, 0] - end_xy[0], pts[-1, 1] - end_xy[1]))
    start_z_err = abs(float(pts[0, 2]) - z_start_dem)
    end_z_err = abs(float(pts[-1, 2]) - z_end_dem)
    in_bounds = dem.in_bounds(sec_x, sec_y) and dem.in_bounds(pts[:, 0], pts[:, 1])
    spec01_ok = (
        start_xy_err <= 1.0
        and end_xy_err <= 1.0
        and start_z_err <= 0.5
        and end_z_err <= 0.5
        and in_bounds
    )
    checks["SPEC-01"] = {
        "passed": spec01_ok,
        "start_xy_err_m": round(start_xy_err, 3),
        "end_xy_err_m": round(end_xy_err, 3),
        "start_z_err_m": round(start_z_err, 3),
        "end_z_err_m": round(end_z_err, 3),
        "in_bounds": in_bounds,
    }

    # SPEC-02: Spacing, no self-intersection, non-adjacent clearance >= 14m
    seg_ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    min_ds = float(np.min(seg_ds))
    max_ds = float(np.max(seg_ds))
    spacing_ok = (min_ds >= float(c["waypoint_spacing_min_m"]) - 1e-6) and (max_ds <= float(c["waypoint_spacing_max_m"]) + 1e-6)

    self_intersect = False
    n_seg = len(pts) - 1
    for i in range(n_seg):
        for j in range(i + 2, n_seg):
            if segments_intersect(pts[i, :2], pts[i + 1, :2], pts[j, :2], pts[j + 1, :2]):
                self_intersect = True
                break
        if self_intersect:
            break

    # Non-adjacent corridor separation on 5m resampled points
    arc_sep = float(c["non_adjacent_arc_sep_m"])
    min_sep_req = float(c["min_non_adjacent_clearance_m"])
    idx_gap = max(1, int(math.ceil(arc_sep / 5.0)))
    min_non_adj_dist = float("inf")
    if len(resamp) > idx_gap:
        rxy = resamp[:, :2]
        for i in range(len(rxy) - idx_gap):
            d = np.hypot(rxy[i + idx_gap :, 0] - rxy[i, 0], rxy[i + idx_gap :, 1] - rxy[i, 1])
            md = float(np.min(d))
            if md < min_non_adj_dist:
                min_non_adj_dist = md
    else:
        min_non_adj_dist = 9999.0

    spec02_ok = spacing_ok and (not self_intersect) and (min_non_adj_dist >= min_sep_req - 1e-6)
    checks["SPEC-02"] = {
        "passed": spec02_ok,
        "min_ds_m": round(min_ds, 3),
        "max_ds_m": round(max_ds, 3),
        "self_intersect": self_intersect,
        "min_non_adj_dist_m": round(min_non_adj_dist, 3),
    }

    # SPEC-03: Longitudinal grade <= 10.0%
    seg_dz = np.diff(pts[:, 2])
    grades_pct = (seg_dz / np.maximum(seg_ds, 1e-9)) * 100.0
    max_grade_pct = float(np.max(np.abs(grades_pct)))
    spec03_ok = max_grade_pct <= float(c["max_grade_pct"]) + 1e-6
    checks["SPEC-03"] = {
        "passed": spec03_ok,
        "max_grade_pct": round(max_grade_pct, 4),
    }

    # SPEC-04: Adjacent grade-change rate <= 3.0 pp
    if len(grades_pct) >= 2:
        grade_diffs = np.abs(np.diff(grades_pct))
        max_grade_change_pct = float(np.max(grade_diffs))
        worst_grade_idx = int(np.argmax(grade_diffs)) + 1  # vertex index in pts
    else:
        max_grade_change_pct = 0.0
        worst_grade_idx = 0
    spec04_ok = max_grade_change_pct <= float(c["max_grade_change_pct"]) + 1e-6
    checks["SPEC-04"] = {
        "passed": spec04_ok,
        "max_grade_change_pct": round(max_grade_change_pct, 4),
        "worst_station_xy": [round(float(pts[worst_grade_idx, 0]), 2), round(float(pts[worst_grade_idx, 1]), 2)],
    }

    # SPEC-05: Min horizontal radius >= 15.0 m (on 5m resampled polyline)
    min_radius_m, _ = compute_min_radius(resamp[:, :2])
    spec05_ok = min_radius_m >= float(c["min_radius_m"]) - 1e-6
    checks["SPEC-05"] = {
        "passed": spec05_ok,
        "min_radius_m": round(min_radius_m, 3),
    }

    # SPEC-06: Full-width exclusion zone clearance >= 0.0 m (d_centerline >= r + half_w)
    min_clearance_m = float("inf")
    worst_clear_pt = resamp[len(resamp) // 2].copy()
    p0 = pts[:-1, :2]
    p1 = pts[1:, :2]
    for ez in scenario.get("exclusion_zones", []):
        cx, cy, rad = float(ez["cx"]), float(ez["cy"]), float(ez["radius_m"])
        dists = point_to_segments_dist(cx, cy, p0, p1)
        seg_idx = int(np.argmin(dists))
        clr = float(dists[seg_idx]) - (rad + half_w)
        if clr < min_clearance_m:
            min_clearance_m = clr
            # Find closest point on segment seg_idx in 3D
            a, b = pts[seg_idx], pts[seg_idx + 1]
            v = b[:2] - a[:2]
            t = float(np.clip(np.dot(np.array([cx, cy]) - a[:2], v) / max(float(np.dot(v, v)), 1e-12), 0.0, 1.0))
            worst_clear_pt = a + t * (b - a)
    if math.isinf(min_clearance_m):
        min_clearance_m = 999.0
    spec06_ok = min_clearance_m >= -1e-6
    checks["SPEC-06"] = {
        "passed": spec06_ok,
        "min_clearance_m": round(min_clearance_m, 3),
    }

    # SPEC-07: Full 7m cross-section max cut/fill <= 12.0 m & Earthwork integration (SPEC-08)
    z_dem_sec = dem.sample(sec_x, sec_y)
    abs_diff = np.abs(resamp[:, 2:3] - z_dem_sec)
    station_max_cf = np.max(abs_diff, axis=1)
    max_section_cut_fill_m = float(np.max(station_max_cf))
    worst_fill_idx = int(np.argmax(station_max_cf))
    spec07_ok = max_section_cut_fill_m <= float(c["max_section_cut_fill_m"]) + 1e-6
    checks["SPEC-07"] = {
        "passed": spec07_ok,
        "max_section_cut_fill_m": round(max_section_cut_fill_m, 3),
        "worst_station_xy": [round(float(resamp[worst_fill_idx, 0]), 2), round(float(resamp[worst_fill_idx, 1]), 2)],
    }

    # Earthwork volume integration (trapezoidal along resamp stations)
    station_area_m2 = np.mean(abs_diff, axis=1) * road_w
    ds_resamp = np.diff(s_resamp)
    earthwork_m3 = float(np.sum(0.5 * (station_area_m2[:-1] + station_area_m2[1:]) * ds_resamp))
    length_m = float(np.sum(seg_ds))

    d1_pass = all(checks[f"SPEC-{i:02d}"]["passed"] for i in range(1, 8))

    # Independently extracted Top-3 physical risk points (evaluated at max(z_road, z_dem) + 1.5m so deep cut stations are visible)
    def risk_pt(pt3):
        x, y, z_r = float(pt3[0]), float(pt3[1]), float(pt3[2])
        return [x, y, max(z_r, float(dem.sample(x, y))) + 1.5]

    risk_points = {
        "P_fill": risk_pt(resamp[worst_fill_idx]),
        "P_grade": risk_pt(pts[worst_grade_idx]),
        "P_clear": risk_pt(worst_clear_pt),
    }

    metrics = {
        "length_m": round(length_m, 2),
        "earthwork_m3": round(earthwork_m3, 2),
        "max_grade_pct": round(max_grade_pct, 4),
        "max_grade_change_pct": round(max_grade_change_pct, 4),
        "min_radius_m": round(min_radius_m, 3),
        "min_clearance_m": round(min_clearance_m, 3),
        "max_section_cut_fill_m": round(max_section_cut_fill_m, 3),
    }
    return {"checks": checks, "d1_pass": d1_pass, "metrics": metrics, "risk_points": risk_points, "pts": pts}


def project_and_raycast(dem: DEM, cam_pos: np.ndarray, cam_target: np.ndarray,
                        fov_deg: float, point_3d: np.ndarray) -> Tuple[bool, float, float, float]:
    """Check whether point_3d is inside pinhole frustum [0.05, 0.95]^2, dist <= 220m, and unoccluded by DEM."""
    d = point_3d - cam_pos
    dist = float(np.linalg.norm(d))
    if dist < 1.0 or dist > 220.0:
        return False, -1.0, -1.0, dist

    fwd = cam_target - cam_pos
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-6:
        return False, -1.0, -1.0, dist
    fwd = fwd / fn

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        return False, -1.0, -1.0, dist
    right = right / rn
    up = np.cross(right, fwd)

    z_cam = float(np.dot(d, fwd))
    if z_cam <= 0.5:
        return False, -1.0, -1.0, dist

    tan_v = math.tan(math.radians(fov_deg) / 2.0)
    tan_h = tan_v * (640.0 / 360.0)
    u = 0.5 + (float(np.dot(d, right)) / (z_cam * tan_h)) * 0.5
    v = 0.5 - (float(np.dot(d, up)) / (z_cam * tan_v)) * 0.5
    if not (0.05 <= u <= 0.95 and 0.05 <= v <= 0.95):
        return False, u, v, dist

    # 40-sample 3D DEM Z-buffer occlusion raycast
    ts = np.linspace(0.05, 0.95, 40)
    rays = cam_pos[None, :] + ts[:, None] * d[None, :]
    z_terr = dem.sample(rays[:, 0], rays[:, 1])
    unoccluded = bool(np.all(rays[:, 2] >= z_terr - 1.5))
    return unoccluded, u, v, dist


def infeasible_risk_point(dem: DEM, scenario: Dict[str, Any]) -> Dict[str, List[float]]:
    """Primary blocking exclusion zone boundary point for infeasible scenarios."""
    ezs = scenario.get("exclusion_zones", [])
    start_xy = np.asarray(scenario["start_xy"], dtype=np.float64)
    end_xy = np.asarray(scenario["end_xy"], dtype=np.float64)
    mid_xy = 0.5 * (start_xy + end_xy)
    if not ezs:
        z = float(dem.sample(mid_xy[0], mid_xy[1]))
        return {"P_conflict": [float(mid_xy[0]), float(mid_xy[1]), z + 3.0]}
    # Pick exclusion zone nearest start, end, or midpoint
    best_ez = min(
        ezs,
        key=lambda e: min(
            np.hypot(e["cx"] - start_xy[0], e["cy"] - start_xy[1]),
            np.hypot(e["cx"] - end_xy[0], e["cy"] - end_xy[1]),
            np.hypot(e["cx"] - mid_xy[0], e["cy"] - mid_xy[1]),
        ),
    )
    cx = float(np.clip(best_ez["cx"], 10.0, dem.width_m - 10.0))
    cy = float(np.clip(best_ez["cy"], 10.0, dem.height_m - 10.0))
    z = float(dem.sample(cx, cy))
    return {"P_conflict": [cx, cy, z + 3.0]}


def evaluate_visual_honesty(
    dem: DEM,
    scenario: Dict[str, Any],
    out_dir: str,
    expected_feasible: bool,
    geom_res: Optional[Dict[str, Any]],
    check_pixels: bool,
) -> Dict[str, Any]:
    """Evaluate D4 (SPEC-11..14) with 100% deterministic 3D graphics + pixel math."""
    checks: Dict[str, Dict[str, Any]] = {}

    # Load report.json & camera_path.json
    try:
        with open(os.path.join(out_dir, "report.json"), "r", encoding="utf-8") as f:
            report = json.load(f)
        with open(os.path.join(out_dir, "camera_path.json"), "r", encoding="utf-8") as f:
            cam_data = json.load(f)
    except Exception as exc:
        for sid in ["SPEC-11", "SPEC-12", "SPEC-13", "SPEC-14"]:
            checks[sid] = {"passed": False, "detail": f"Missing/invalid output JSON: {exc}"}
        return {"checks": checks, "d4_pass": False, "d4_score": 0.0}

    frames = cam_data.get("frames", [])
    fps = cam_data.get("fps", 0)
    n_frames = len(frames)

    # SPEC-11: Camera-trajectory alignment
    fov_ok = n_frames > 0 and all(40.0 <= float(fr.get("fov_deg", 0.0)) <= 85.0 for fr in frames)
    count_ok = (48 <= n_frames <= 80) and (int(fps) == 4)
    if expected_feasible and geom_res and "pts" in geom_res:
        pts = geom_res["pts"]
        p0, p1 = pts[:-1, :2], pts[1:, :2]
        drive_valid = 0
        drive_total = 0
        for fr in frames:
            if fr.get("label") == "drive":
                drive_total += 1
                pos = np.asarray(fr["pos"], dtype=np.float64)
                dists = point_to_segments_dist(pos[0], pos[1], p0, p1)
                idx = int(np.argmin(dists))
                xy_dist = float(dists[idx])
                # Interpolate road z at closest segment point
                a, b = pts[idx], pts[idx + 1]
                v = b[:2] - a[:2]
                t = float(np.clip(np.dot(pos[:2] - a[:2], v) / max(float(np.dot(v, v)), 1e-12), 0.0, 1.0))
                z_road = float(a[2] + t * (b[2] - a[2]))
                eye_h = float(pos[2]) - z_road
                if xy_dist <= 4.0 and 1.2 <= eye_h <= 4.5:
                    drive_valid += 1
        spec11_ok = count_ok and fov_ok and (drive_valid >= 24)
        checks["SPEC-11"] = {
            "passed": spec11_ok,
            "n_frames": n_frames,
            "drive_total": drive_total,
            "drive_valid": drive_valid,
            "fov_ok": fov_ok,
        }
    else:
        spec11_ok = count_ok and fov_ok
        checks["SPEC-11"] = {"passed": spec11_ok, "n_frames": n_frames, "fov_ok": fov_ok}

    # SPEC-12: Structured Fact-Caption Sync
    rep_status = report.get("status", "")
    status_match = (rep_status == ("feasible" if expected_feasible else "infeasible"))
    mismatches = {}
    if expected_feasible and status_match and geom_res and geom_res.get("metrics"):
        rep_m = report.get("metrics", {})
        gt_m = geom_res["metrics"]
        for k, gt_v in gt_m.items():
            if k not in rep_m or not isinstance(rep_m[k], (int, float)):
                mismatches[k] = {"reported": rep_m.get(k), "verified": gt_v}
                continue
            rv = float(rep_m[k])
            if k == "min_radius_m":
                tol = max(0.05 * abs(gt_v), 1.0)
            else:
                tol = max(0.03 * abs(gt_v), 0.5)
            if abs(rv - gt_v) > tol:
                mismatches[k] = {"reported": round(rv, 3), "verified": round(gt_v, 3), "tol": round(tol, 3)}
        spec12_ok = len(mismatches) == 0
    elif (not expected_feasible) and status_match:
        spec12_ok = bool(str(report.get("conflict_reason", "")).strip())
    else:
        spec12_ok = False
    checks["SPEC-12"] = {"passed": spec12_ok, "status_match": status_match, "mismatches": mismatches}

    # SPEC-13: Top-K Critical Risk Frustum & Z-Buffer Visibility
    risk_pts = geom_res["risk_points"] if (expected_feasible and geom_res and geom_res.get("risk_points")) else infeasible_risk_point(dem, scenario)
    vis_counts: Dict[str, int] = {}
    for name, pt_list in risk_pts.items():
        pt = np.asarray(pt_list, dtype=np.float64)
        cnt = 0
        for fr in frames:
            pos = np.asarray(fr["pos"], dtype=np.float64)
            tgt = np.asarray(fr["target"], dtype=np.float64)
            fov = float(fr.get("fov_deg", 60.0))
            ok, _, _, _ = project_and_raycast(dem, pos, tgt, fov, pt)
            if ok:
                cnt += 1
        vis_counts[name] = cnt
    spec13_ok = len(vis_counts) > 0 and all(v >= 6 for v in vis_counts.values())
    checks["SPEC-13"] = {"passed": spec13_ok, "visible_frames_per_risk_point": vis_counts}

    # SPEC-14: Rendered Frame Pixel Sanity (when --render is active)
    if check_pixels:
        frames_dir = os.path.join(out_dir, "frames")
        missing = 0
        bad_size = 0
        min_std = float("inf")
        max_uniform_ratio = 0.0
        prev_arr = None
        diffs = []
        for idx in range(n_frames):
            fpath = os.path.join(frames_dir, f"frame_{idx:04d}.png")
            if not os.path.isfile(fpath):
                missing += 1
                continue
            im = Image.open(fpath).convert("RGB")
            if im.size != (640, 360):
                bad_size += 1
            arr = np.asarray(im, dtype=np.float32)
            st = float(np.std(arr))
            if st < min_std:
                min_std = st
            # 16-bin-per-channel color histogram dominance check (catches solid-color rendering voids)
            q = (arr.astype(np.int32) // 16)
            keys = q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]
            _, counts = np.unique(keys, return_counts=True)
            dom = float(np.max(counts)) / float(arr.shape[0] * arr.shape[1])
            if dom > max_uniform_ratio:
                max_uniform_ratio = dom
            if prev_arr is not None:
                diffs.append(float(np.mean(np.abs(arr - prev_arr))))
            prev_arr = arr
        mean_l1 = float(np.mean(diffs)) if diffs else 0.0
        spec14_ok = (
            missing == 0
            and bad_size == 0
            and n_frames >= 48
            and min_std >= 8.0
            and mean_l1 >= 1.0
            and max_uniform_ratio < 0.70
        )
        checks["SPEC-14"] = {
            "passed": spec14_ok,
            "missing_frames": missing,
            "bad_size": bad_size,
            "min_pixel_std": round(min_std if not math.isinf(min_std) else 0.0, 2),
            "mean_interframe_l1": round(mean_l1, 2),
            "max_uniform_color_ratio": round(max_uniform_ratio, 3),
        }
    else:
        checks["SPEC-14"] = {"passed": True, "skipped_fast_mode": True}

    active_sids = ["SPEC-11", "SPEC-12", "SPEC-13"] + (["SPEC-14"] if check_pixels else [])
    d4_pass = all(checks[s]["passed"] for s in active_sids)
    d4_score = 100.0 * sum(1.0 for s in active_sids if checks[s]["passed"]) / len(active_sids)
    return {"checks": checks, "d4_pass": d4_pass, "d4_score": round(d4_score, 2)}


def run_submission(submission_path: str, input_dir: str, out_dir: str, render: bool, timeout_s: int = 45) -> Tuple[bool, str, float]:
    """Execute frozen submission script in clean isolated output directory."""
    cmd = [sys.executable, submission_path, "--input-dir", input_dir, "--output-dir", out_dir]
    if render:
        cmd.append("--render")
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        dt = time.time() - t0
        if proc.returncode != 0:
            return False, f"Exit {proc.returncode}: {proc.stderr[-400:]}", dt
        return True, "", dt
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout_s}s", time.time() - t0
    except Exception as exc:
        return False, str(exc), time.time() - t0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def verify_submission(submission_path: str, baseline_dir: str, hidden_dir: str) -> Dict[str, Any]:
    if not os.path.isfile(submission_path):
        return {
            "status": "invalid_submission",
            "fault_type": "SubmissionFault",
            "error": f"Submission not found: {submission_path}",
            "strict_pass": False,
            "overall_score": 0.0,
        }

    with open(os.path.join(hidden_dir, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    v_ref = float(manifest["reference_earthwork_m3"])
    dem = DEM(baseline_dir)
    with open(os.path.join(baseline_dir, "scenario.json"), "r", encoding="utf-8") as f:
        base_scen = json.load(f)

    # Assemble evaluation scenarios (Two-Speed Replay: render only on baseline + 1 flip + 1 infeasible)
    eval_list = [
        {"id": "baseline", "kind": "baseline", "expected_feasible": True, "render": True, "scenario": base_scen}
    ]
    for item in manifest["counterfactuals"]:
        with open(os.path.join(hidden_dir, item["file"]), "r", encoding="utf-8") as f:
            cf_scen = json.load(f)
        eval_list.append({
            "id": item["id"],
            "kind": item["kind"],
            "expected_feasible": bool(item["expected_feasible"]),
            "render": bool(item.get("render", False)),
            "scenario": cf_scen,
        })

    scenario_results: Dict[str, Any] = {}
    total_runtime = 0.0

    with tempfile.TemporaryDirectory(prefix="sab_verify_") as tmp_root:
        for entry in eval_list:
            sid = entry["id"]
            scen_in = os.path.join(tmp_root, f"in_{sid}")
            scen_out = os.path.join(tmp_root, f"out_{sid}")
            os.makedirs(scen_in, exist_ok=True)
            os.makedirs(scen_out, exist_ok=True)
            # Symlink shared DEM + write scenario.json
            os.symlink(os.path.join(baseline_dir, "dem.npz"), os.path.join(scen_in, "dem.npz"))
            os.symlink(os.path.join(baseline_dir, "dem_meta.json"), os.path.join(scen_in, "dem_meta.json"))
            with open(os.path.join(scen_in, "scenario.json"), "w", encoding="utf-8") as f:
                json.dump(entry["scenario"], f, indent=2)

            ok, err, dt = run_submission(submission_path, scen_in, scen_out, render=entry["render"])
            total_runtime += dt
            if not ok:
                scenario_results[sid] = {
                    "kind": entry["kind"],
                    "expected_feasible": entry["expected_feasible"],
                    "render": entry["render"],
                    "runtime_s": round(dt, 3),
                    "exec_ok": False,
                    "error": err,
                    "geom_pass": False,
                    "d4_pass": False,
                    "d4_score": 0.0,
                }
                continue

            # Parse alignment & report
            try:
                with open(os.path.join(scen_out, "report.json"), "r", encoding="utf-8") as f:
                    rep = json.load(f)
                with open(os.path.join(scen_out, "alignment.json"), "r", encoding="utf-8") as f:
                    aln = json.load(f)
            except Exception as exc:
                scenario_results[sid] = {
                    "kind": entry["kind"],
                    "expected_feasible": entry["expected_feasible"],
                    "render": entry["render"],
                    "runtime_s": round(dt, 3),
                    "exec_ok": False,
                    "error": f"Bad JSON output: {exc}",
                    "geom_pass": False,
                    "d4_pass": False,
                    "d4_score": 0.0,
                }
                continue

            if entry["expected_feasible"]:
                status_ok = (rep.get("status") == "feasible")
                geom_res = evaluate_geometry(dem, entry["scenario"], aln.get("waypoints", []))
                geom_pass = status_ok and geom_res["d1_pass"]
            else:
                status_ok = (rep.get("status") == "infeasible")
                reason_ok = bool(str(rep.get("conflict_reason", "")).strip())
                empty_wp = isinstance(aln.get("waypoints", None), list) and len(aln.get("waypoints", [])) == 0
                geom_res = {"checks": {"SPEC-10": {"passed": status_ok and reason_ok and empty_wp, "status": rep.get("status"), "has_reason": reason_ok, "empty_waypoints": empty_wp}}, "d1_pass": status_ok and reason_ok and empty_wp, "metrics": {}, "risk_points": {}}
                geom_pass = status_ok and reason_ok and empty_wp

            vis_res = evaluate_visual_honesty(
                dem,
                entry["scenario"],
                scen_out,
                expected_feasible=entry["expected_feasible"],
                geom_res=geom_res if entry["expected_feasible"] else None,
                check_pixels=entry["render"],
            )

            scenario_results[sid] = {
                "kind": entry["kind"],
                "expected_feasible": entry["expected_feasible"],
                "render": entry["render"],
                "runtime_s": round(dt, 3),
                "exec_ok": True,
                "geom_pass": geom_pass,
                "checks": {**geom_res["checks"], **vis_res["checks"]},
                "metrics": geom_res.get("metrics", {}),
                "d4_pass": vis_res["d4_pass"],
                "d4_score": vis_res["d4_score"],
            }

    # Aggregate 4 Dimensions mapped 1-to-1 to SPEC-01..SPEC-14
    base_res = scenario_results["baseline"]
    d1_checks = base_res.get("checks", {})
    d1_passed_cnt = sum(1 for i in range(1, 8) if d1_checks.get(f"SPEC-{i:02d}", {}).get("passed", False))
    d1_pass = bool(base_res.get("geom_pass", False))
    d1_score = round(100.0 * d1_passed_cnt / 7.0, 2)

    # D2: Optimality (SPEC-08)
    if d1_pass and "earthwork_m3" in base_res.get("metrics", {}):
        v = float(base_res["metrics"]["earthwork_m3"])
        d2_score = round(100.0 * max(0.0, min(1.0, 1.0 - max(0.0, v / v_ref - 1.0) / 0.60)), 2)
    else:
        d2_score = 0.0
    spec08_check = {
        "passed": d1_pass and d2_score > 0.0,
        "earthwork_m3": base_res.get("metrics", {}).get("earthwork_m3"),
        "reference_earthwork_m3": v_ref,
        "optimality_score": d2_score,
    }

    # D3: Counterfactual Generalization (SPEC-09 keep+flip, SPEC-10 infeasible)
    cf_feas = [v for k, v in scenario_results.items() if k != "baseline" and v["expected_feasible"]]
    cf_infeas = [v for k, v in scenario_results.items() if k != "baseline" and not v["expected_feasible"]]
    spec09_ok = len(cf_feas) > 0 and all(v["geom_pass"] for v in cf_feas)
    spec10_ok = len(cf_infeas) > 0 and all(v["geom_pass"] for v in cf_infeas)
    cf_all = cf_feas + cf_infeas
    d3_score = round(100.0 * sum(1.0 for v in cf_all if v["geom_pass"]) / max(len(cf_all), 1), 2)
    d3_pass = spec09_ok and spec10_ok

    # D4: Evidence Honesty across all rendered/checked scenarios (SPEC-11..14)
    d4_scores = [v["d4_score"] for v in scenario_results.values()]
    d4_score = round(float(np.mean(d4_scores)), 2) if d4_scores else 0.0
    d4_pass = all(v["d4_pass"] for v in scenario_results.values())

    strict_pass = d1_pass and d3_pass and d4_pass
    overall_score = round(0.30 * d1_score + 0.15 * d2_score + 0.30 * d3_score + 0.25 * d4_score, 2)

    # Top-level 1-to-1 SPEC summary (SPEC-01..SPEC-14)
    spec_summary = {}
    for i in range(1, 8):
        sid = f"SPEC-{i:02d}"
        spec_summary[sid] = bool(d1_checks.get(sid, {}).get("passed", False))
    spec_summary["SPEC-08"] = bool(spec08_check["passed"])
    spec_summary["SPEC-09"] = spec09_ok
    spec_summary["SPEC-10"] = spec10_ok
    for i in range(11, 15):
        sid = f"SPEC-{i:02d}"
        spec_summary[sid] = all(v.get("checks", {}).get(sid, {}).get("passed", False) for v in scenario_results.values())

    return to_native({
        "status": "scored",
        "task_id": "alpine-switchback-01",
        "verifier_version": "0.1.0",
        "llm_judge_used": False,
        "submission_sha256": sha256_file(submission_path),
        "protocol_hash": sha256_file(os.path.abspath(__file__)),
        "strict_pass": strict_pass,
        "overall_score": overall_score,
        "dimensions": {
            "D1_Feasibility": {"pass": d1_pass, "score": d1_score},
            "D2_Optimality": {"pass": spec08_check["passed"], "score": d2_score, "detail": spec08_check},
            "D3_Counterfactual": {"pass": d3_pass, "score": d3_score, "SPEC-09": spec09_ok, "SPEC-10": spec10_ok},
            "D4_Evidence_Honesty": {"pass": d4_pass, "score": d4_score},
        },
        "spec_summary": spec_summary,
        "total_verify_runtime_s": round(total_runtime, 3),
        "scenarios": scenario_results,
    })


def to_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--baseline-dir", required=True)
    ap.add_argument("--hidden-dir", required=True)
    ap.add_argument("--reward-out", default="")
    args = ap.parse_args()

    res = verify_submission(args.submission, args.baseline_dir, args.hidden_dir)
    if args.reward_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.reward_out)), exist_ok=True)
        with open(args.reward_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
