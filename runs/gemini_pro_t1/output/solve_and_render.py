#!/usr/bin/env python3
"""
SpatialAuditBench: alpine-switchback-01
Autonomous Alpine Highway Alignment, Counterfactual Generalization &
Verifiable Visual Evidence Audit.

Pure Python 3 stdlib + numpy + PIL (no network, no scipy).
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Terrain & Scenario Loaders
# ---------------------------------------------------------------------------

class Terrain:
    """2D Digital Elevation Model with bilinear interpolation and gradients."""

    def __init__(self, input_dir: str) -> None:
        dem_path = os.path.join(input_dir, "dem.npz")
        meta_path = os.path.join(input_dir, "dem_meta.json")
        data = np.load(dem_path)
        self.z = np.asarray(data["z"], dtype=np.float64)
        self.x = np.asarray(data["x"], dtype=np.float64)
        self.y = np.asarray(data["y"], dtype=np.float64)
        self.ny, self.nx = self.z.shape

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.x0 = float(self.x[0])
        self.y0 = float(self.y[0])
        self.dx = float((self.x[-1] - self.x[0]) / max(1, self.nx - 1))
        self.dy = float((self.y[-1] - self.y[0]) / max(1, self.ny - 1))
        self.width_m = float(self.meta.get("width_m", self.x[-1] - self.x[0]))
        self.height_m = float(self.meta.get("height_m", self.y[-1] - self.y[0]))
        self.x_max = self.x0 + self.width_m
        self.y_max = self.y0 + self.height_m
        self.resolution_m = float(self.meta.get("resolution_m", 0.5 * (self.dx + self.dy)))

        self.gy, self.gx = np.gradient(self.z, self.dy, self.dx)
        self.slope = np.hypot(self.gx, self.gy)
        self.z_min = float(np.min(self.z))
        self.z_max = float(np.max(self.z))

    def z_scalar(self, px: float, py: float) -> float:
        u = (px - self.x0) / self.dx
        v = (py - self.y0) / self.dy
        if u < 0.0:
            u = 0.0
        elif u > self.nx - 1.000001:
            u = self.nx - 1.000001
        if v < 0.0:
            v = 0.0
        elif v > self.ny - 1.000001:
            v = self.ny - 1.000001
        ix = int(u)
        iy = int(v)
        fx = u - ix
        fy = v - iy
        row0 = self.z[iy]
        row1 = self.z[iy + 1]
        return float(
            (1.0 - fx) * (1.0 - fy) * row0[ix]
            + fx * (1.0 - fy) * row0[ix + 1]
            + (1.0 - fx) * fy * row1[ix]
            + fx * fy * row1[ix + 1]
        )

    def z_array(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        u = np.clip((px - self.x0) / self.dx, 0.0, self.nx - 1.000001)
        v = np.clip((py - self.y0) / self.dy, 0.0, self.ny - 1.000001)
        ix = np.floor(u).astype(np.int32)
        iy = np.floor(v).astype(np.int32)
        fx = u - ix
        fy = v - iy
        return (
            (1.0 - fx) * (1.0 - fy) * self.z[iy, ix]
            + fx * (1.0 - fy) * self.z[iy, ix + 1]
            + (1.0 - fx) * fy * self.z[iy + 1, ix]
            + fx * fy * self.z[iy + 1, ix + 1]
        )

    def grad_scalar(self, px: float, py: float) -> Tuple[float, float]:
        ix = int(round((px - self.x0) / self.dx))
        iy = int(round((py - self.y0) / self.dy))
        if ix < 0:
            ix = 0
        elif ix >= self.nx:
            ix = self.nx - 1
        if iy < 0:
            iy = 0
        elif iy >= self.ny:
            iy = self.ny - 1
        return float(self.gx[iy, ix]), float(self.gy[iy, ix])

    def grad_array(self, px: np.ndarray, py: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ix = np.clip(np.rint((px - self.x0) / self.dx).astype(np.int32), 0, self.nx - 1)
        iy = np.clip(np.rint((py - self.y0) / self.dy).astype(np.int32), 0, self.ny - 1)
        return self.gx[iy, ix], self.gy[iy, ix]


class Scenario:
    """Task parameters and engineering constraints from scenario.json."""

    def __init__(self, input_dir: str) -> None:
        with open(os.path.join(input_dir, "scenario.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.raw = raw
        self.scenario_id = str(raw.get("scenario_id", "unknown"))
        self.start_xy = (float(raw["start_xy"][0]), float(raw["start_xy"][1]))
        self.end_xy = (float(raw["end_xy"][0]), float(raw["end_xy"][1]))
        self.road_width_m = float(raw.get("road_width_m", 7.0))
        self.half_width_m = 0.5 * self.road_width_m

        self.exclusion_zones: List[Dict[str, Any]] = []
        for idx, ez in enumerate(raw.get("exclusion_zones", [])):
            self.exclusion_zones.append({
                "id": str(ez.get("id", f"EZ-{idx + 1}")),
                "cx": float(ez["cx"]),
                "cy": float(ez["cy"]),
                "radius_m": float(ez["radius_m"]),
            })

        if self.exclusion_zones:
            self.ez_cx = np.array([z["cx"] for z in self.exclusion_zones], dtype=np.float64)
            self.ez_cy = np.array([z["cy"] for z in self.exclusion_zones], dtype=np.float64)
            self.ez_r = np.array([z["radius_m"] for z in self.exclusion_zones], dtype=np.float64)
        else:
            self.ez_cx = np.zeros((0,), dtype=np.float64)
            self.ez_cy = np.zeros((0,), dtype=np.float64)
            self.ez_r = np.zeros((0,), dtype=np.float64)

        c = raw.get("constraints", {})
        self.max_grade_pct = float(c.get("max_grade_pct", 10.0))
        self.max_grade_change_pct = float(c.get("max_grade_change_pct", 3.0))
        self.min_radius_m = float(c.get("min_radius_m", 15.0))
        self.max_section_cut_fill_m = float(c.get("max_section_cut_fill_m", 18.0))
        self.min_non_adjacent_clearance_m = float(c.get("min_non_adjacent_clearance_m", 14.0))
        self.non_adjacent_arc_sep_m = float(c.get("non_adjacent_arc_sep_m", 80.0))
        self.waypoint_spacing_min_m = float(c.get("waypoint_spacing_min_m", 2.0))
        self.waypoint_spacing_max_m = float(c.get("waypoint_spacing_max_m", 10.0))


# ---------------------------------------------------------------------------
# Geometry Helpers & Clearance Queries
# ---------------------------------------------------------------------------

def point_ok_scalar(px: float, py: float, terrain: Terrain, sc: Scenario, margin: float) -> bool:
    hw = sc.half_width_m + margin
    if px <= terrain.x0 + hw or px >= terrain.x_max - hw:
        return False
    if py <= terrain.y0 + hw or py >= terrain.y_max - hw:
        return False
    for ez in sc.exclusion_zones:
        dx = px - ez["cx"]
        dy = py - ez["cy"]
        lim = ez["radius_m"] + hw
        if dx * dx + dy * dy < lim * lim:
            return False
    return True


def segment_ok_scalar(
    ax: float, ay: float, bx: float, by: float, terrain: Terrain, sc: Scenario, margin: float
) -> bool:
    hw = sc.half_width_m + margin
    if ax <= terrain.x0 + hw or ax >= terrain.x_max - hw:
        return False
    if bx <= terrain.x0 + hw or bx >= terrain.x_max - hw:
        return False
    if ay <= terrain.y0 + hw or ay >= terrain.y_max - hw:
        return False
    if by <= terrain.y0 + hw or by >= terrain.y_max - hw:
        return False
    vx = bx - ax
    vy = by - ay
    vv = vx * vx + vy * vy
    for ez in sc.exclusion_zones:
        cx = ez["cx"]
        cy = ez["cy"]
        if vv > 1e-12:
            t = ((cx - ax) * vx + (cy - ay) * vy) / vv
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            qx = ax + t * vx
            qy = ay + t * vy
        else:
            qx, qy = ax, ay
        dx = qx - cx
        dy = qy - cy
        lim = ez["radius_m"] + hw
        if dx * dx + dy * dy < lim * lim:
            return False
    return True


def point_to_segments_dist(cx: float, cy: float, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return min distance from (cx, cy) to each segment i and closest point parameter t in [0,1]."""
    a = pts[:-1, :2]
    b = pts[1:, :2]
    v = b - a
    vv = np.sum(v * v, axis=1)
    pc = np.array([cx, cy], dtype=np.float64)
    w = pc - a
    t = np.where(vv > 1e-12, np.sum(w * v, axis=1) / np.maximum(vv, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    q = a + t[:, None] * v
    d = np.hypot(q[:, 0] - cx, q[:, 1] - cy)
    return d, t


def signed_clearance_grid(xs: np.ndarray, ys: np.ndarray, terrain: Terrain, sc: Scenario) -> np.ndarray:
    """Exact SDF to Free = [hw, W-hw] x [hw, H-hw] \\ Union B(c_i, r_i + hw)."""
    hw = sc.half_width_m
    X, Y = np.meshgrid(xs, ys)
    sdf = np.minimum.reduce([
        X - (terrain.x0 + hw),
        (terrain.x_max - hw) - X,
        Y - (terrain.y0 + hw),
        (terrain.y_max - hw) - Y,
    ])
    for ez in sc.exclusion_zones:
        d = np.hypot(X - ez["cx"], Y - ez["cy"]) - (ez["radius_m"] + hw)
        sdf = np.minimum(sdf, d)
    return sdf


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return (
        min(ax, bx) - 1e-9 <= cx <= max(ax, bx) + 1e-9
        and min(ay, by) - 1e-9 <= cy <= max(ay, by) + 1e-9
    )


def segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    dx, dy = float(d[0]), float(d[1])
    # Fast bbox reject
    if max(ax, bx) < min(cx, dx) - 1e-9 or max(cx, dx) < min(ax, bx) - 1e-9:
        return False
    if max(ay, by) < min(cy, dy) - 1e-9 or max(cy, dy) < min(ay, by) - 1e-9:
        return False
    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)
    eps = 1e-9
    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
        o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
    ):
        return True
    if abs(o1) <= eps and _on_segment(ax, ay, bx, by, cx, cy):
        return True
    if abs(o2) <= eps and _on_segment(ax, ay, bx, by, dx, dy):
        return True
    if abs(o3) <= eps and _on_segment(cx, cy, dx, dy, ax, ay):
        return True
    if abs(o4) <= eps and _on_segment(cx, cy, dx, dy, bx, by):
        return True
    return False


def has_self_intersection(pts_xy: np.ndarray) -> bool:
    n_seg = len(pts_xy) - 1
    if n_seg < 3:
        return False
    a = pts_xy[:-1]
    b = pts_xy[1:]
    minx = np.minimum(a[:, 0], b[:, 0])
    maxx = np.maximum(a[:, 0], b[:, 0])
    miny = np.minimum(a[:, 1], b[:, 1])
    maxy = np.maximum(a[:, 1], b[:, 1])
    for i in range(n_seg - 2):
        # vectorized bbox check against j >= i + 2
        j0 = i + 2
        hit = (
            (maxx[i] >= minx[j0:] - 1e-9)
            & (maxx[j0:] >= minx[i] - 1e-9)
            & (maxy[i] >= miny[j0:] - 1e-9)
            & (maxy[j0:] >= miny[i] - 1e-9)
        )
        if np.any(hit):
            js = np.nonzero(hit)[0] + j0
            for j in js:
                if segments_intersect(a[i], b[i], a[j], b[j]):
                    return True
    return False


def arc_length_2d(pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0,), dtype=np.float64)
    if len(pts) == 1:
        return np.zeros((1,), dtype=np.float64)
    d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    return np.concatenate([[0.0], np.cumsum(d)])


def arc_length_3d(pts: np.ndarray) -> np.ndarray:
    if len(pts) <= 1:
        return np.zeros((len(pts),), dtype=np.float64)
    diff = np.diff(pts[:, :3], axis=0)
    d = np.linalg.norm(diff, axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def resample_polyline_uniform(pts: np.ndarray, target_ds: float = 5.0, use_3d: bool = False) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    s = arc_length_3d(pts) if (use_3d and pts.shape[1] >= 3) else arc_length_2d(pts)
    L = float(s[-1])
    if L <= 1e-9:
        return pts.copy()
    n_seg = max(2, int(round(L / target_ds)))
    us = np.linspace(0.0, L, n_seg + 1)
    cols = [np.interp(us, s, pts[:, k]) for k in range(pts.shape[1])]
    return np.stack(cols, axis=1)


def resample_polyline_step(pts: np.ndarray, step: float = 5.0, use_3d: bool = False) -> np.ndarray:
    """Resample at exact step spacing from 0 to L, including exact endpoint."""
    pts = np.asarray(pts, dtype=np.float64)
    s = arc_length_3d(pts) if (use_3d and pts.shape[1] >= 3) else arc_length_2d(pts)
    L = float(s[-1])
    if L <= 1e-9:
        return pts.copy()
    us = np.arange(0.0, L, step, dtype=np.float64)
    if L - us[-1] > 1e-6:
        us = np.append(us, L)
    else:
        us[-1] = L
    cols = [np.interp(us, s, pts[:, k]) for k in range(pts.shape[1])]
    return np.stack(cols, axis=1)


def compute_normals_2d(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m = len(pts)
    tang = np.zeros((m, 2), dtype=np.float64)
    if m < 2:
        tang[:, 0] = 1.0
    else:
        diff = np.diff(pts[:, :2], axis=0)
        d0 = math.hypot(float(diff[0, 0]), float(diff[0, 1]))
        tang[0] = diff[0] / max(d0, 1e-12)
        d1 = math.hypot(float(diff[-1, 0]), float(diff[-1, 1]))
        tang[-1] = diff[-1] / max(d1, 1e-12)
        if m > 2:
            t_mid = pts[2:, :2] - pts[:-2, :2]
            tn = np.hypot(t_mid[:, 0], t_mid[:, 1])[:, None]
            tang[1:-1] = t_mid / np.maximum(tn, 1e-12)
    norm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    return tang, norm


def min_curve_radius_on_pts(pts_xy: np.ndarray, angle_thresh_deg: float = 1.0) -> Tuple[float, int]:
    """Return (min_radius_m, station_idx) across consecutive triples with turning angle > thresh."""
    m = len(pts_xy)
    min_r = float("inf")
    min_idx = 0
    for k in range(1, m - 1):
        a = pts_xy[k - 1]
        b = pts_xy[k]
        c = pts_xy[k + 1]
        v1 = b - a
        v2 = c - b
        l1 = math.hypot(float(v1[0]), float(v1[1]))
        l2 = math.hypot(float(v2[0]), float(v2[1]))
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cos_a = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
        cos_a = max(-1.0, min(1.0, cos_a))
        ang_deg = math.degrees(math.acos(cos_a))
        if ang_deg > angle_thresh_deg:
            l3 = math.hypot(float(c[0] - a[0]), float(c[1] - a[1]))
            area2 = abs(float(v1[0] * (c[1] - a[1]) - v1[1] * (c[0] - a[0])))
            if area2 > 1e-9:
                r = (l1 * l2 * l3) / (2.0 * area2)
            else:
                r = 0.0
            if r < min_r:
                min_r = r
                min_idx = k
    if not math.isfinite(min_r):
        return 9999.0, 0
    return float(min_r), min_idx


def min_non_adjacent_separation(pts_xy: np.ndarray, arc_sep_m: float) -> Tuple[float, int, int]:
    s = arc_length_2d(pts_xy)
    m = len(pts_xy)
    if m < 2 or s[-1] < arc_sep_m:
        return 9999.0, 0, 0
    best_d2 = float("inf")
    best_i, best_j = 0, 0
    # Compute in chunks to keep memory tiny even for long paths
    px = pts_xy[:, 0]
    py = pts_xy[:, 1]
    j_ptr = 0
    for i in range(m):
        while j_ptr < m and s[j_ptr] - s[i] < arc_sep_m:
            j_ptr += 1
        if j_ptr >= m:
            break
        dx = px[j_ptr:] - px[i]
        dy = py[j_ptr:] - py[i]
        d2 = dx * dx + dy * dy
        k = int(np.argmin(d2))
        if float(d2[k]) < best_d2:
            best_d2 = float(d2[k])
            best_i = i
            best_j = j_ptr + k
    if not math.isfinite(best_d2):
        return 9999.0, 0, 0
    return math.sqrt(best_d2), best_i, best_j


# ---------------------------------------------------------------------------
# Independent Engineering Audit & Metrics (SPEC-01 .. SPEC-08, SPEC-12)
# ---------------------------------------------------------------------------

def audit_alignment(
    waypoints: np.ndarray,
    terrain: Terrain,
    sc: Scenario,
    strict_eps: float = 0.0,
) -> Tuple[bool, List[str], Dict[str, float], Dict[str, Dict[str, Any]]]:
    """Independently verify SPEC-01..07 and compute SPEC-08/12 metrics and Top-3 risks."""
    pts = np.asarray(waypoints, dtype=np.float64)
    failures: List[str] = []
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        return False, ["Invalid waypoint array"], {}, {}

    # SPEC-01: Endpoints & DEM Bounds
    s_xy = np.array(sc.start_xy, dtype=np.float64)
    e_xy = np.array(sc.end_xy, dtype=np.float64)
    zs_dem = terrain.z_scalar(sc.start_xy[0], sc.start_xy[1])
    ze_dem = terrain.z_scalar(sc.end_xy[0], sc.end_xy[1])
    if float(np.hypot(pts[0, 0] - s_xy[0], pts[0, 1] - s_xy[1])) > 1.0 - strict_eps:
        failures.append("SPEC-01: start XY mismatch")
    if abs(float(pts[0, 2]) - zs_dem) > 0.5 - min(strict_eps, 0.2):
        failures.append("SPEC-01: start Z mismatch")
    if float(np.hypot(pts[-1, 0] - e_xy[0], pts[-1, 1] - e_xy[1])) > 1.0 - strict_eps:
        failures.append("SPEC-01: end XY mismatch")
    if abs(float(pts[-1, 2]) - ze_dem) > 0.5 - min(strict_eps, 0.2):
        failures.append("SPEC-01: end Z mismatch")

    # Resample at 5.0 m for SPEC-05, SPEC-07, SPEC-08
    st_2d = resample_polyline_step(pts, 5.0, use_3d=False)
    st_3d = resample_polyline_step(pts, 5.0, use_3d=True)
    hw = sc.half_width_m
    offsets = np.linspace(-hw, hw, 15)

    # Check corridor bounds on both waypoints and 5.0 m stations across 15 transverse offsets
    for check_pts in (pts, st_2d):
        _, nrm = compute_normals_2d(check_pts)
        sx = check_pts[:, 0:1] + nrm[:, 0:1] * offsets[None, :]
        sy = check_pts[:, 1:2] + nrm[:, 1:2] * offsets[None, :]
        if (
            np.min(sx) <= terrain.x0 + strict_eps
            or np.max(sx) >= terrain.x_max - strict_eps
            or np.min(sy) <= terrain.y0 + strict_eps
            or np.max(sy) >= terrain.y_max - strict_eps
        ):
            failures.append("SPEC-01: corridor exits DEM bounds")
            break

    # SPEC-02: Sampling, Continuity & Corridor Separation
    diff = np.diff(pts, axis=0)
    ds = np.hypot(diff[:, 0], diff[:, 1])
    if float(np.min(ds)) < sc.waypoint_spacing_min_m + strict_eps:
        failures.append(f"SPEC-02: min ds={np.min(ds):.3f}")
    if float(np.max(ds)) > sc.waypoint_spacing_max_m - strict_eps:
        failures.append(f"SPEC-02: max ds={np.max(ds):.3f}")
    if has_self_intersection(pts[:, :2]):
        failures.append("SPEC-02: self-intersection detected")

    min_sep_2d, _, _ = min_non_adjacent_separation(pts[:, :2], sc.non_adjacent_arc_sep_m - 0.5)
    dense_pts = resample_polyline_step(pts, 2.0, use_3d=False)
    min_sep_dense, _, _ = min_non_adjacent_separation(dense_pts[:, :2], sc.non_adjacent_arc_sep_m - 0.5)
    min_sep = min(min_sep_2d, min_sep_dense)
    if min_sep < sc.min_non_adjacent_clearance_m + strict_eps:
        failures.append(f"SPEC-02: non-adjacent clearance {min_sep:.2f}m < {sc.min_non_adjacent_clearance_m}m")

    # SPEC-03: Longitudinal Grade Limit
    grades = (diff[:, 2] / np.maximum(ds, 1e-12)) * 100.0
    max_grade_pct = float(np.max(np.abs(grades)))
    if max_grade_pct > sc.max_grade_pct - strict_eps:
        failures.append(f"SPEC-03: max_grade={max_grade_pct:.3f}%")

    # SPEC-04: Vertical Curvature / Grade-Change Rate
    if len(grades) >= 2:
        dg = np.abs(np.diff(grades))
        max_dg_idx = int(np.argmax(dg))
        max_grade_change_pct = float(dg[max_dg_idx])
        p_grade_xy = pts[max_dg_idx + 1, :2]
        p_grade_zr = float(pts[max_dg_idx + 1, 2])
    else:
        max_grade_change_pct = 0.0
        p_grade_xy = pts[len(pts) // 2, :2]
        p_grade_zr = float(pts[len(pts) // 2, 2])
    if max_grade_change_pct > sc.max_grade_change_pct - strict_eps:
        failures.append(f"SPEC-04: max_grade_change={max_grade_change_pct:.3f}%")

    # SPEC-05: Minimum Horizontal Curve Radius (check 2D & 3D resampled at 5.0m + raw waypoints)
    r_2d, _ = min_curve_radius_on_pts(st_2d[:, :2], 1.0)
    r_3d, _ = min_curve_radius_on_pts(st_3d[:, :2], 1.0)
    r_raw, _ = min_curve_radius_on_pts(pts[:, :2], 1.0)
    min_radius_check = min(r_2d, r_3d, r_raw)
    if min_radius_check < sc.min_radius_m + strict_eps:
        failures.append(f"SPEC-05: min_radius={min_radius_check:.2f}m (2d={r_2d:.2f}, 3d={r_3d:.2f}, raw={r_raw:.2f})")
    min_radius_m = float(r_2d)

    # SPEC-06: Full-Width Exclusion Clearance
    if sc.exclusion_zones:
        min_clearance_m = float("inf")
        p_clear_xy = pts[0, :2].copy()
        p_clear_zr = float(pts[0, 2])
        p_clear_zone = sc.exclusion_zones[0]["id"]
        for ez in sc.exclusion_zones:
            dists, ts = point_to_segments_dist(ez["cx"], ez["cy"], pts)
            idx_min = int(np.argmin(dists))
            clr = float(dists[idx_min]) - (ez["radius_m"] + hw)
            if clr < min_clearance_m:
                min_clearance_m = clr
                tt = float(ts[idx_min])
                q = (1.0 - tt) * pts[idx_min] + tt * pts[idx_min + 1]
                p_clear_xy = q[:2]
                p_clear_zr = float(q[2])
                p_clear_zone = ez["id"]
        if min_clearance_m < 0.0 + strict_eps:
            failures.append(f"SPEC-06: min_clearance={min_clearance_m:.3f}m at {p_clear_zone}")
    else:
        min_clearance_m = 999.0
        mid_i = len(pts) // 2
        p_clear_xy = pts[mid_i, :2].copy()
        p_clear_zr = float(pts[mid_i, 2])
        p_clear_zone = "none"

    # SPEC-07 & SPEC-08: Full Cross-Section Cut/Fill Ceiling & Earthwork Volume
    _, nrm_st = compute_normals_2d(st_2d)
    sx_st = st_2d[:, 0:1] + nrm_st[:, 0:1] * offsets[None, :]
    sy_st = st_2d[:, 1:2] + nrm_st[:, 1:2] * offsets[None, :]
    z_dem_st = terrain.z_array(sx_st, sy_st)
    abs_cf = np.abs(st_2d[:, 2:3] - z_dem_st)
    station_max_cf = np.max(abs_cf, axis=1)
    max_cf_idx = int(np.argmax(station_max_cf))
    max_section_cut_fill_m = float(station_max_cf[max_cf_idx])
    p_fill_xy = st_2d[max_cf_idx, :2]
    p_fill_zr = float(st_2d[max_cf_idx, 2])
    if max_section_cut_fill_m > sc.max_section_cut_fill_m - strict_eps:
        failures.append(f"SPEC-07: max_section_cut_fill={max_section_cut_fill_m:.3f}m")

    # Trapezoidal integration along 5.0 m stations for SPEC-08 earthwork volume
    mean_cf_st = np.mean(abs_cf, axis=1)
    ds_st = np.hypot(np.diff(st_2d[:, 0]), np.diff(st_2d[:, 1]))
    earthwork_m3 = float(np.sum(0.5 * (mean_cf_st[:-1] + mean_cf_st[1:]) * ds_st) * sc.road_width_m)

    # Total horizontal length
    length_m = float(np.sum(ds))

    metrics = {
        "length_m": round(length_m, 3),
        "earthwork_m3": round(earthwork_m3, 2),
        "max_grade_pct": round(max_grade_pct, 4),
        "max_grade_change_pct": round(max_grade_change_pct, 4),
        "min_radius_m": round(min_radius_m, 3),
        "min_clearance_m": round(min_clearance_m, 3),
        "max_section_cut_fill_m": round(max_section_cut_fill_m, 3),
    }

    def risk_pt(xy: np.ndarray, zr: float, extra: Dict[str, Any]) -> Dict[str, Any]:
        x, y = float(xy[0]), float(xy[1])
        zd = terrain.z_scalar(x, y)
        return {
            "pos": [x, y, max(zr, zd) + 1.5],
            "road_z": zr,
            "dem_z": zd,
            **extra,
        }

    # Also collect distinct near-tied stations for P_fill and P_grade (robustness to verifier rounding)
    fill_ties: List[List[float]] = []
    for idx_f in np.argsort(-station_max_cf):
        if station_max_cf[idx_f] < max_section_cut_fill_m - 0.35 and len(fill_ties) >= 1:
            break
        xf, yf = float(st_2d[idx_f, 0]), float(st_2d[idx_f, 1])
        zf_r = float(st_2d[idx_f, 2])
        if all(math.hypot(xf - p0[0], yf - p0[1]) >= 28.0 for p0 in fill_ties):
            fill_ties.append([xf, yf, max(zf_r, terrain.z_scalar(xf, yf)) + 1.5])
            if len(fill_ties) >= 3:
                break

    grade_ties: List[List[float]] = []
    if len(grades) >= 2:
        for idx_g in np.argsort(-dg):
            if dg[idx_g] < max_grade_change_pct - 0.12 and len(grade_ties) >= 1:
                break
            xg, yg = float(pts[idx_g + 1, 0]), float(pts[idx_g + 1, 1])
            zg_r = float(pts[idx_g + 1, 2])
            if all(math.hypot(xg - p0[0], yg - p0[1]) >= 28.0 for p0 in grade_ties):
                grade_ties.append([xg, yg, max(zg_r, terrain.z_scalar(xg, yg)) + 1.5])
                if len(grade_ties) >= 3:
                    break
    else:
        grade_ties.append([float(p_grade_xy[0]), float(p_grade_xy[1]), max(p_grade_zr, terrain.z_scalar(float(p_grade_xy[0]), float(p_grade_xy[1]))) + 1.5])

    clear_zone_center = [sc.exclusion_zones[0]["cx"], sc.exclusion_zones[0]["cy"]] if sc.exclusion_zones else None
    if sc.exclusion_zones:
        for ez in sc.exclusion_zones:
            if ez["id"] == p_clear_zone:
                clear_zone_center = [ez["cx"], ez["cy"]]
                break

    risks = {
        "fill": risk_pt(p_fill_xy, p_fill_zr, {"value": max_section_cut_fill_m, "kind": "P_fill", "ties": fill_ties}),
        "grade": risk_pt(p_grade_xy, p_grade_zr, {"value": max_grade_change_pct, "kind": "P_grade", "ties": grade_ties}),
        "clear": risk_pt(p_clear_xy, p_clear_zr, {"value": min_clearance_m, "zone_id": p_clear_zone, "zone_center": clear_zone_center, "kind": "P_clear"}),
    }

    return len(failures) == 0, failures, metrics, risks


# ---------------------------------------------------------------------------
# Topological Feasibility Gate & Blocking Zone Identification (SPEC-10)
# ---------------------------------------------------------------------------

def _bfs_connected_mask(free: np.ndarray, sx: int, sy: int, ex: int, ey: int) -> Tuple[bool, np.ndarray, np.ndarray]:
    """4-connected BFS flood fill on a boolean grid. Returns (connected, from_start, from_end)."""
    ny, nx = free.shape
    from_start = np.zeros_like(free, dtype=bool)
    if 0 <= sx < nx and 0 <= sy < ny and free[sy, sx]:
        q = collections.deque([(sx, sy)])
        from_start[sy, sx] = True
        while q:
            cx, cy = q.popleft()
            if cx > 0 and free[cy, cx - 1] and not from_start[cy, cx - 1]:
                from_start[cy, cx - 1] = True
                q.append((cx - 1, cy))
            if cx + 1 < nx and free[cy, cx + 1] and not from_start[cy, cx + 1]:
                from_start[cy, cx + 1] = True
                q.append((cx + 1, cy))
            if cy > 0 and free[cy - 1, cx] and not from_start[cy - 1, cx]:
                from_start[cy - 1, cx] = True
                q.append((cx, cy - 1))
            if cy + 1 < ny and free[cy + 1, cx] and not from_start[cy + 1, cx]:
                from_start[cy + 1, cx] = True
                q.append((cx, cy + 1))

    connected = bool(0 <= ex < nx and 0 <= ey < ny and from_start[ey, ex])
    from_end = np.zeros_like(free, dtype=bool)
    if not connected and 0 <= ex < nx and 0 <= ey < ny and free[ey, ex]:
        q = collections.deque([(ex, ey)])
        from_end[ey, ex] = True
        while q:
            cx, cy = q.popleft()
            if cx > 0 and free[cy, cx - 1] and not from_end[cy, cx - 1]:
                from_end[cy, cx - 1] = True
                q.append((cx - 1, cy))
            if cx + 1 < nx and free[cy, cx + 1] and not from_end[cy, cx + 1]:
                from_end[cy, cx + 1] = True
                q.append((cx + 1, cy))
            if cy > 0 and free[cy - 1, cx] and not from_end[cy - 1, cx]:
                from_end[cy - 1, cx] = True
                q.append((cx, cy - 1))
            if cy + 1 < ny and free[cy + 1, cx] and not from_end[cy + 1, cx]:
                from_end[cy + 1, cx] = True
                q.append((cx, cy + 1))
    return connected, from_start, from_end


def _exact_disk_barrier_check(terrain: Terrain, sc: Scenario) -> Tuple[bool, List[int]]:
    """Exact union-find check for impassable inflated disk barriers touching walls."""
    m = len(sc.exclusion_zones)
    if m == 0:
        return False, []
    hw = sc.half_width_m
    # Virtual wall nodes: m=left, m+1=right, m+2=bottom, m+3=top
    parent = list(range(m + 4))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, ez in enumerate(sc.exclusion_zones):
        cx, cy, r = ez["cx"], ez["cy"], ez["radius_m"]
        # Gap to wall < road_width_m means centerline cannot pass between disk and wall
        if cx - r < terrain.x0 + sc.road_width_m:
            union(i, m)
        if cx + r > terrain.x_max - sc.road_width_m:
            union(i, m + 1)
        if cy - r < terrain.y0 + sc.road_width_m:
            union(i, m + 2)
        if cy + r > terrain.y_max - sc.road_width_m:
            union(i, m + 3)

    for i in range(m):
        zi = sc.exclusion_zones[i]
        for j in range(i + 1, m):
            zj = sc.exclusion_zones[j]
            if math.hypot(zi["cx"] - zj["cx"], zi["cy"] - zj["cy"]) < zi["radius_m"] + zj["radius_m"] + sc.road_width_m:
                union(i, j)

    # Check if start and end are strictly on opposite sides of any wall-to-wall cluster
    # Also handled by fine BFS; here we just flag if any opposite wall pair is bridged
    wall_pairs = [(m, m + 1), (m + 2, m + 3)]
    bridged = []
    for wa, wb in wall_pairs:
        if find(wa) == find(wb):
            root = find(wa)
            bridged.extend([i for i in range(m) if find(i) == root])
    return len(bridged) > 0, sorted(set(bridged))


def _dist_point_to_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    vv = vx * vx + vy * vy
    if vv <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / vv))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def rank_blocking_zones(
    terrain: Terrain, sc: Scenario, from_start: Optional[np.ndarray] = None,
    from_end: Optional[np.ndarray] = None, xs: Optional[np.ndarray] = None, ys: Optional[np.ndarray] = None
) -> List[Dict[str, Any]]:
    """Rank exclusion zones by how directly they block start/end or the barrier frontier."""
    hw = sc.half_width_m
    sx, sy = sc.start_xy
    ex, ey = sc.end_xy
    midx, midy = 0.5 * (sx + ex), 0.5 * (sy + ey)
    scored: List[Tuple[int, float, Dict[str, Any]]] = []

    frontier_pts: Optional[np.ndarray] = None
    if from_start is not None and from_end is not None and xs is not None and ys is not None:
        # Compute approximate distance from each zone to the closest start-side and end-side free pixels
        fs_iy, fs_ix = np.nonzero(from_start)
        fe_iy, fe_ix = np.nonzero(from_end)
        has_both = len(fs_ix) > 0 and len(fe_ix) > 0
    else:
        has_both = False

    for ez in sc.exclusion_zones:
        cx, cy, r = ez["cx"], ez["cy"], ez["radius_m"]
        ds = math.hypot(sx - cx, sy - cy) - (r + hw)
        de = math.hypot(ex - cx, ey - cy) - (r + hw)
        if ds < 0.0 or de < 0.0:
            # Tier 0: directly encloses an endpoint (most negative clearance first)
            scored.append((0, min(ds, de), ez))
            continue
        d_seg = _dist_point_to_seg(cx, cy, sx, sy, ex, ey) - (r + hw)
        d_mid = math.hypot(midx - cx, midy - cy) - r
        if has_both:
            # Subsample reachable sets for speed
            step_s = max(1, len(fs_ix) // 1500)
            step_e = max(1, len(fe_ix) // 1500)
            dist_fs = float(np.min(np.hypot(xs[fs_ix[::step_s]] - cx, ys[fs_iy[::step_s]] - cy))) - (r + hw)
            dist_fe = float(np.min(np.hypot(xs[fe_ix[::step_e]] - cx, ys[fe_iy[::step_e]] - cy))) - (r + hw)
            if dist_fs < 20.0 and dist_fe < 20.0:
                scored.append((1, max(0.0, d_seg) + 0.1 * max(0.0, d_mid), ez))
                continue
        scored.append((2, d_seg + 0.1 * d_mid, ez))

    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored]


def check_topological_feasibility(
    terrain: Terrain, sc: Scenario
) -> Tuple[bool, str, List[Dict[str, Any]]]:
    """
    Check full-width topological connectivity between start_xy and end_xy.
    Returns (is_connected, conflict_reason, ranked_blocking_zones).
    """
    hw = sc.half_width_m
    sx, sy = sc.start_xy
    ex, ey = sc.end_xy

    # 1. Endpoint bounds check
    if not (terrain.x0 + hw <= sx <= terrain.x_max - hw and terrain.y0 + hw <= sy <= terrain.y_max - hw):
        return (
            False,
            f"Start point ({sx:.1f}, {sy:.1f}) is too close to DEM boundary for road half-width {hw:.1f} m.",
            rank_blocking_zones(terrain, sc),
        )
    if not (terrain.x0 + hw <= ex <= terrain.x_max - hw and terrain.y0 + hw <= ey <= terrain.y_max - hw):
        return (
            False,
            f"End point ({ex:.1f}, {ey:.1f}) is too close to DEM boundary for road half-width {hw:.1f} m.",
            rank_blocking_zones(terrain, sc),
        )

    # 2. Endpoint exclusion zone enclosure check
    for ez in sc.exclusion_zones:
        d = math.hypot(sx - ez["cx"], sy - ez["cy"])
        if d < ez["radius_m"] + hw:
            return (
                False,
                f"Start point ({sx:.1f}, {sy:.1f}) is enclosed by exclusion zone {ez['id']} "
                f"(distance {d:.1f} m < required {ez['radius_m'] + hw:.1f} m).",
                rank_blocking_zones(terrain, sc),
            )
    for ez in sc.exclusion_zones:
        d = math.hypot(ex - ez["cx"], ey - ez["cy"])
        if d < ez["radius_m"] + hw:
            return (
                False,
                f"End point ({ex:.1f}, {ey:.1f}) is enclosed by exclusion zone {ez['id']} "
                f"(distance {d:.1f} m < required {ez['radius_m'] + hw:.1f} m).",
                rank_blocking_zones(terrain, sc),
            )

    if not sc.exclusion_zones:
        return True, "", []

    # 3. Grid flood-fill at res = 2.0 m (fast)
    res = max(2.0, min(terrain.width_m, terrain.height_m) / 300.0)
    xs = np.arange(terrain.x0, terrain.x_max + 1e-6, res)
    ys = np.arange(terrain.y0, terrain.y_max + 1e-6, res)
    sdf = signed_clearance_grid(xs, ys, terrain, sc)
    si = int(round((sx - terrain.x0) / res))
    syi = int(round((sy - terrain.y0) / res))
    ei = int(round((ex - terrain.x0) / res))
    eyi = int(round((ey - terrain.y0) / res))
    si = max(0, min(len(xs) - 1, si))
    syi = max(0, min(len(ys) - 1, syi))
    ei = max(0, min(len(xs) - 1, ei))
    eyi = max(0, min(len(ys) - 1, eyi))

    # Strict pass at 2.0 m
    free_strict = sdf >= 0.0
    free_strict[syi, si] = True
    free_strict[eyi, ei] = True
    conn, fs, fe = _bfs_connected_mask(free_strict, si, syi, ei, eyi)
    if conn:
        return True, "", []

    # Optimistic pass at 2.0 m (if disconnected here, mathematically impossible to pass!)
    # Max distance from any point in cell to cell center is sqrt(2)*res/2
    diag_slack = 0.72 * res
    free_opt = sdf >= -diag_slack
    free_opt[syi, si] = True
    free_opt[eyi, ei] = True
    conn_opt, fs_opt, fe_opt = _bfs_connected_mask(free_opt, si, syi, ei, eyi)
    if not conn_opt:
        ranked = rank_blocking_zones(terrain, sc, fs_opt, fe_opt, xs, ys)
        ids = ", ".join(z["id"] for z in ranked[:3])
        return (
            False,
            f"Exclusion zone barrier ({ids}) completely separates start and end for full "
            f"{sc.road_width_m:.1f} m road width.",
            ranked,
        )

    # Borderline narrow gap: refine to 1.0 m (if feasible grid size)
    res_fine = 1.0
    if (terrain.width_m / res_fine) * (terrain.height_m / res_fine) <= 750000:
        xsf = np.arange(terrain.x0, terrain.x_max + 1e-6, res_fine)
        ysf = np.arange(terrain.y0, terrain.y_max + 1e-6, res_fine)
        sdff = signed_clearance_grid(xsf, ysf, terrain, sc)
        sif = max(0, min(len(xsf) - 1, int(round((sx - terrain.x0) / res_fine))))
        syif = max(0, min(len(ysf) - 1, int(round((sy - terrain.y0) / res_fine))))
        eif = max(0, min(len(xsf) - 1, int(round((ex - terrain.x0) / res_fine))))
        eyif = max(0, min(len(ysf) - 1, int(round((ey - terrain.y0) / res_fine))))
        free_f = sdff >= -0.05
        free_f[syif, sif] = True
        free_f[eyif, eif] = True
        conn_f, fs_f, fe_f = _bfs_connected_mask(free_f, sif, syif, eif, eyif)
        if not conn_f:
            ranked = rank_blocking_zones(terrain, sc, fs_f, fe_f, xsf, ysf)
            ids = ", ".join(z["id"] for z in ranked[:3])
            return (
                False,
                f"No full-width ({sc.road_width_m:.1f} m) passage exists through exclusion zone barrier ({ids}).",
                ranked,
            )

    return True, "", []


# ---------------------------------------------------------------------------
# Exact L1 Vertical Profile Optimizer (Multi-Stage ADMM)
# ---------------------------------------------------------------------------

def optimize_vertical_profile(
    pts_xy: np.ndarray,
    terrain: Terrain,
    sc: Scenario,
    g_lim: float,
    dg_lim: float,
    cf_lim: float,
) -> Optional[Tuple[np.ndarray, float]]:
    """
    Minimize SPEC-08 full cross-section L1 earthwork volume along fixed pts_xy
    subject to exact endpoints, grade limit, grade-change limit, and 15-sample
    cross-section cut/fill limit.
    Returns (z_full, earthwork_m3) or None if box bounds are infeasible.
    """
    pts = np.asarray(pts_xy, dtype=np.float64)
    m = len(pts)
    z_start = terrain.z_scalar(float(pts[0, 0]), float(pts[0, 1]))
    z_end = terrain.z_scalar(float(pts[-1, 0]), float(pts[-1, 1]))
    if m == 2:
        ds0 = math.hypot(float(pts[1, 0] - pts[0, 0]), float(pts[1, 1] - pts[0, 1]))
        if ds0 > 1e-9 and abs(z_end - z_start) / ds0 > g_lim:
            return None
        z_full = np.array([z_start, z_end], dtype=np.float64)
        return z_full, 0.0

    n_seg = m - 1
    diff = np.diff(pts, axis=0)
    ds = np.hypot(diff[:, 0], diff[:, 1])
    if np.any(ds < 1e-6):
        return None

    _, nrm = compute_normals_2d(pts)
    offs = np.linspace(-sc.half_width_m, sc.half_width_m, 15)
    sx = pts[:, 0:1] + nrm[:, 0:1] * offs[None, :]
    sy = pts[:, 1:2] + nrm[:, 1:2] * offs[None, :]
    t_mat = np.sort(terrain.z_array(sx, sy), axis=1)

    z_lo = t_mat[:, -1] - cf_lim
    z_hi = t_mat[:, 0] + cf_lim
    if np.any(z_lo[1:-1] > z_hi[1:-1]):
        return None
    if z_start < z_lo[0] - 0.5 or z_start > z_hi[0] + 0.5:
        return None
    if z_end < z_lo[-1] - 0.5 or z_end > z_hi[-1] + 0.5:
        return None

    # Trapezoidal weights matching SPEC-08
    w = np.zeros(m, dtype=np.float64)
    w[0] = 0.5 * ds[0]
    w[-1] = 0.5 * ds[-1]
    w[1:-1] = 0.5 * (ds[:-1] + ds[1:])
    w *= sc.road_width_m

    # Shift elevations for numerical conditioning
    z0_shift = z_start
    n = m - 2
    ts = t_mat[1:-1] - z0_shift
    lo = z_lo[1:-1] - z0_shift
    hi = z_hi[1:-1] - z0_shift
    ze = z_end - z0_shift

    d1 = np.zeros((n_seg, m), dtype=np.float64)
    idx = np.arange(n_seg)
    d1[idx, idx] = -1.0 / ds
    d1[idx, idx + 1] = 1.0 / ds
    d2 = d1[1:] - d1[:-1]

    a1 = d1[:, 1:-1]
    b1 = -(d1[:, -1] * ze)
    a2 = d2[:, 1:-1]
    b2 = -(d2[:, -1] * ze)

    w_norm = w[1:-1] / max(float(np.mean(w[1:-1])), 1e-9)
    k_off = 15
    slopes = np.arange(k_off + 1, dtype=np.float64) * 2.0 - k_off
    t_left = np.concatenate([np.full((n, 1), -1e18), ts], axis=1)
    t_right = np.concatenate([ts, np.full((n, 1), 1e18)], axis=1)
    row_idx = np.arange(n)

    def prox_v(a: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        cand = a[:, None] - (alpha[:, None] / k_off) * slopes[None, :]
        in_int = (cand >= t_left) & (cand <= t_right)
        has_int = np.any(in_int, axis=1)
        idx_int = np.argmax(in_int, axis=1)
        idx_bp = np.argmax(cand < t_right, axis=1)
        res = np.where(has_int, cand[row_idx, idx_int], t_right[row_idx, idx_bp])
        return np.clip(res, lo, hi)

    u = np.clip(np.median(ts, axis=1), lo, hi)
    v = u.copy()
    p = a1 @ u - b1
    q = a2 @ u - b2
    yv = np.zeros_like(u)
    yp = np.zeros_like(p)
    yq = np.zeros_like(q)

    # Precompute Gram matrices once; add gentle quadratic grade-change regularizer
    # to produce smoother vertical curves and avoid flat ties at dg_lim.
    g1 = a1.T @ a1
    g2 = a2.T @ a2
    eye_n = np.eye(n, dtype=np.float64)
    w_dg_l2 = 120.0

    stages = [
        (2.0, 2000.0, 4000.0, 200),
        (0.5, 20000.0, 40000.0, 220),
        (0.1, 200000.0, 400000.0, 260),
        (0.02, 1000000.0, 2000000.0, 260),
    ]
    prev_rv, prev_rp, prev_rq = 2.0, 2000.0, 4000.0
    z_full = np.empty(m, dtype=np.float64)
    z_full[0] = z_start
    z_full[-1] = z_end

    for st_i, (rv, rp, rq, nit) in enumerate(stages):
        if st_i > 0:
            yv *= prev_rv / rv
            yp *= prev_rp / rp
            yq *= prev_rq / rq
        prev_rv, prev_rp, prev_rq = rv, rp, rq
        h_mat = rv * eye_n + rp * g1 + (rq + w_dg_l2) * g2
        h_inv = np.linalg.inv(h_mat)
        a1t = rp * a1.T
        a2t = rq * a2.T
        const_l2 = w_dg_l2 * (a2.T @ b2)
        alpha = w_norm / rv
        for _ in range(nit):
            rhs = rv * (v - yv) + a1t @ (p + b1 - yp) + a2t @ (q + b2 - yq) + const_l2
            u = h_inv @ rhs
            v = prox_v(u + yv, alpha)
            au1 = a1 @ u - b1
            au2 = a2 @ u - b2
            p = np.clip(au1 + yp, -g_lim, g_lim)
            q = np.clip(au2 + yq, -dg_lim, dg_lim)
            yv += u - v
            yp += au1 - p
            yq += au2 - q

        z_full[1:-1] = u + z0_shift
        mg = float(np.max(np.abs(d1 @ z_full)))
        mdg = float(np.max(np.abs(d2 @ z_full)))
        mcf = float(np.max(np.abs(z_full[:, None] - t_mat)))
        if mg <= g_lim + 1.5e-4 and mdg <= dg_lim + 1.5e-4 and mcf <= cf_lim + 2e-3:
            break

    ew = float(np.sum(np.mean(np.abs(z_full[:, None] - t_mat), axis=1) * w))
    return z_full, ew


# ---------------------------------------------------------------------------
# Path Smoothing, Curvature Enforcement, Separation Repair & Contour-Hugging
# ---------------------------------------------------------------------------

def _enforce_min_radius(
    pts: np.ndarray,
    min_r_target: float,
    terrain: Terrain,
    sc: Scenario,
    margin: float,
    max_iters: int = 60,
) -> np.ndarray:
    p = pts.copy()
    m = len(p)
    if m < 3:
        return p
    for it in range(max_iters):
        min_r, _ = min_curve_radius_on_pts(p, 1.0)
        if min_r >= min_r_target:
            break
        delta = np.zeros_like(p)
        counts = np.zeros(m, dtype=np.float64)
        for k in range(1, m - 1):
            a = p[k - 1]
            b = p[k]
            c = p[k + 1]
            v1 = b - a
            v2 = c - b
            l1 = math.hypot(float(v1[0]), float(v1[1]))
            l2 = math.hypot(float(v2[0]), float(v2[1]))
            if l1 < 1e-6 or l2 < 1e-6:
                continue
            cos_a = max(-1.0, min(1.0, float(v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
            ang = math.degrees(math.acos(cos_a))
            if ang <= 1.0:
                continue
            l3 = math.hypot(float(c[0] - a[0]), float(c[1] - a[1]))
            area2 = abs(float(v1[0] * (c[1] - a[1]) - v1[1] * (c[0] - a[0])))
            r = (l1 * l2 * l3) / (2.0 * area2) if area2 > 1e-9 else 0.0
            if r < min_r_target * 1.12:
                # Smooth a 5-point window around the tight bend
                w_lo = max(1, k - 2)
                w_hi = min(m - 1, k + 3)
                for j in range(w_lo, w_hi):
                    strength = 0.45 if j == k else (0.30 if abs(j - k) == 1 else 0.16)
                    mid = 0.5 * (p[j - 1] + p[j + 1])
                    delta[j] += strength * (mid - p[j])
                    counts[j] += 1.0
        moved = False
        for j in range(1, m - 1):
            if counts[j] > 0.0:
                cand = p[j] + delta[j] / counts[j]
                if segment_ok_scalar(p[j - 1, 0], p[j - 1, 1], cand[0], cand[1], terrain, sc, margin) and \
                   segment_ok_scalar(cand[0], cand[1], p[j + 1, 0], p[j + 1, 1], terrain, sc, margin):
                    p[j] = cand
                    moved = True
                else:
                    # Try smaller step or push radially away from closest blocking zone
                    for scale in (0.5, 0.25):
                        c2 = p[j] + (delta[j] / counts[j]) * scale
                        if segment_ok_scalar(p[j - 1, 0], p[j - 1, 1], c2[0], c2[1], terrain, sc, margin) and \
                           segment_ok_scalar(c2[0], c2[1], p[j + 1, 0], p[j + 1, 1], terrain, sc, margin):
                            p[j] = c2
                            moved = True
                            break
        if (it + 1) % 6 == 0:
            p = resample_polyline_uniform(p, 5.0, use_3d=False)
            p[0] = sc.start_xy
            p[-1] = sc.end_xy
            m = len(p)
        if not moved:
            break
    return p


def _enforce_non_adjacent_separation(
    pts: np.ndarray,
    min_sep_target: float,
    arc_sep_m: float,
    terrain: Terrain,
    sc: Scenario,
    margin: float,
    max_iters: int = 25,
) -> np.ndarray:
    p = pts.copy()
    m = len(p)
    for _ in range(max_iters):
        d_min, ii, jj = min_non_adjacent_separation(p, arc_sep_m - 1.0)
        if d_min >= min_sep_target:
            break
        diff = p[jj] - p[ii]
        dn = math.hypot(float(diff[0]), float(diff[1]))
        if dn < 1e-6:
            # Push perpendicular to tangent at jj
            t = p[min(m - 1, jj + 1)] - p[max(0, jj - 1)]
            tn = math.hypot(float(t[0]), float(t[1])) + 1e-9
            dir_v = np.array([-t[1] / tn, t[0] / tn], dtype=np.float64)
        else:
            dir_v = diff / dn
        push = min(2.0, 0.55 * (min_sep_target - d_min + 0.8))
        # Spread push smoothly over +/- 4 vertices around both ii and jj
        moved = False
        for sign, center in ((-1.0, ii), (1.0, jj)):
            for off in range(-4, 5):
                idx = center + off
                if 1 <= idx <= m - 2:
                    wt = 0.5 * (1.0 + math.cos(math.pi * off / 5.0))
                    cand = p[idx] + sign * push * wt * dir_v
                    if segment_ok_scalar(p[idx - 1, 0], p[idx - 1, 1], cand[0], cand[1], terrain, sc, margin) and \
                       segment_ok_scalar(cand[0], cand[1], p[idx + 1, 0], p[idx + 1, 1], terrain, sc, margin):
                        p[idx] = cand
                        moved = True
        if not moved:
            break
    return p


def _laplacian_smooth(
    pts: np.ndarray, n_iters: int, terrain: Terrain, sc: Scenario, margin: float
) -> np.ndarray:
    p = pts.copy()
    m = len(p)
    for _ in range(n_iters):
        pn = p.copy()
        for k in range(1, m - 1):
            cand = 0.25 * p[k - 1] + 0.5 * p[k] + 0.25 * p[k + 1]
            if point_ok_scalar(float(cand[0]), float(cand[1]), terrain, sc, margin):
                if segment_ok_scalar(float(pn[k - 1, 0]), float(pn[k - 1, 1]), float(cand[0]), float(cand[1]), terrain, sc, margin) and \
                   segment_ok_scalar(float(cand[0]), float(cand[1]), float(p[k + 1, 0]), float(p[k + 1, 1]), terrain, sc, margin):
                    pn[k] = cand
        p = pn
    return p


def refine_candidate(
    raw_xy: np.ndarray,
    terrain: Terrain,
    sc: Scenario,
    margin: float,
    optimize_earthwork: bool = True,
    max_ew_iters: int = 12,
    strict_eps: float = 0.05,
) -> Optional[Tuple[np.ndarray, Dict[str, float], Dict[str, Dict[str, Any]]]]:
    """Smooth, enforce radius/separation, optimize vertical profile, contour-hug for minimal earthwork."""
    g_lim = (sc.max_grade_pct - 0.15) / 100.0 if strict_eps > 0.0 else (sc.max_grade_pct - 0.04) / 100.0
    dg_lim = (sc.max_grade_change_pct - 0.15) / 100.0 if strict_eps > 0.0 else (sc.max_grade_change_pct - 0.04) / 100.0
    cf_lim = sc.max_section_cut_fill_m - (0.5 if strict_eps > 0.0 else 0.15)
    min_r_target = sc.min_radius_m + (1.6 if strict_eps > 0.0 else 0.6)
    min_sep_target = sc.min_non_adjacent_clearance_m + (1.2 if strict_eps > 0.0 else 0.5)

    p = resample_polyline_uniform(raw_xy, 5.0, use_3d=False)
    p[0] = sc.start_xy
    p[-1] = sc.end_xy

    # Initial smoothing + constraint enforcement
    p = _laplacian_smooth(p, 5, terrain, sc, margin)
    p = resample_polyline_uniform(p, 5.0, use_3d=False)
    p = _enforce_non_adjacent_separation(p, min_sep_target, sc.non_adjacent_arc_sep_m, terrain, sc, margin, 25)
    p = _enforce_min_radius(p, min_r_target, terrain, sc, margin, 60)
    p = resample_polyline_uniform(p, 5.0, use_3d=False)
    p[0] = sc.start_xy
    p[-1] = sc.end_xy

    best_wp: Optional[np.ndarray] = None
    best_metrics: Dict[str, float] = {}
    best_risks: Dict[str, Dict[str, Any]] = {}
    best_ew = float("inf")

    def try_eval(p_xy: np.ndarray) -> Optional[np.ndarray]:
        nonlocal best_wp, best_metrics, best_risks, best_ew
        z_res = optimize_vertical_profile(p_xy, terrain, sc, g_lim, dg_lim, cf_lim)
        if z_res is None:
            return None
        zf, _ = z_res
        wp = np.column_stack([p_xy[:, 0], p_xy[:, 1], zf])
        # First check with strict safety margin; fallback to plain pass only if we have nothing better
        ok, _, metrics, risks = audit_alignment(wp, terrain, sc, strict_eps=strict_eps)
        if ok and metrics["earthwork_m3"] < best_ew:
            best_ew = metrics["earthwork_m3"]
            best_wp = wp
            best_metrics = metrics
            best_risks = risks
        return zf

    zf = try_eval(p)
    if zf is None:
        return None

    if optimize_earthwork:
        for _it in range(min(max_ew_iters, 8)):
            zd = terrain.z_array(p[:, 0], p[:, 1])
            gxv, gyv = terrain.grad_array(p[:, 0], p[:, 1])
            err = zf - zd
            _, nrm = compute_normals_2d(p)
            gn = gxv * nrm[:, 0] + gyv * nrm[:, 1]
            # Damp horizontal contour-sliding near tight curves so hairpins never collapse
            damp = np.ones(len(p), dtype=np.float64)
            for k in range(1, len(p) - 1):
                a_p, b_p, c_p = p[k - 1], p[k], p[k + 1]
                v1, v2 = b_p - a_p, c_p - b_p
                l1 = math.hypot(float(v1[0]), float(v1[1]))
                l2 = math.hypot(float(v2[0]), float(v2[1]))
                if l1 > 1e-6 and l2 > 1e-6:
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))))
                    if ang > 1.0:
                        ar2 = abs(float(v1[0] * (c_p[1] - a_p[1]) - v1[1] * (c_p[0] - a_p[0])))
                        rk = l1 * l2 * math.hypot(float(c_p[0] - a_p[0]), float(c_p[1] - a_p[1])) / (2.0 * ar2) if ar2 > 1e-9 else 0.0
                        if rk < 36.0:
                            damp[k] = max(0.0, (rk - 22.0) / 14.0)
            if len(damp) >= 7:
                damp = np.minimum(damp, np.convolve(np.pad(damp, 3, mode="edge"), np.ones(7) / 7.0, mode="valid"))
            step_n = np.clip(0.32 * err * gn / (gn * gn + 0.14), -2.0, 2.0) * damp
            if len(step_n) >= 9:
                step_n = np.convolve(np.pad(step_n, 4, mode="edge"), np.ones(9) / 9.0, mode="valid")
            step_n[0] = 0.0
            step_n[-1] = 0.0

            p_next = p.copy()
            for k in range(1, len(p) - 1):
                if abs(step_n[k]) < 1e-3:
                    continue
                cand = p[k] + nrm[k] * step_n[k]
                if segment_ok_scalar(float(p_next[k - 1, 0]), float(p_next[k - 1, 1]), float(cand[0]), float(cand[1]), terrain, sc, margin) and \
                   segment_ok_scalar(float(cand[0]), float(cand[1]), float(p[k + 1, 0]), float(p[k + 1, 1]), terrain, sc, margin):
                    p_next[k] = cand
            p_next = _laplacian_smooth(p_next, 1, terrain, sc, margin)
            p_next = resample_polyline_uniform(p_next, 5.0, use_3d=False)
            p_next[0] = sc.start_xy
            p_next[-1] = sc.end_xy
            p_next = _enforce_non_adjacent_separation(
                p_next, min_sep_target, sc.non_adjacent_arc_sep_m, terrain, sc, margin, 15
            )
            p_next = _enforce_min_radius(p_next, min_r_target, terrain, sc, margin, 45)
            p_next = resample_polyline_uniform(p_next, 5.0, use_3d=False)
            p_next[0] = sc.start_xy
            p_next[-1] = sc.end_xy

            # Stop early if min_R dropped below target or geometry barely moved
            if min_curve_radius_on_pts(p_next, 1.0)[0] < sc.min_radius_m + 0.5:
                break
            prev_ew = best_ew
            zf_next = try_eval(p_next)
            if zf_next is None:
                break
            p = p_next
            zf = zf_next
            if best_ew < prev_ew - 25.0:
                continue
            if _it >= 2 and best_ew >= prev_ew:
                break

    if best_wp is None:
        return None
    return best_wp, best_metrics, best_risks


# ---------------------------------------------------------------------------
# General 3D Heading + Elevation-Offset State-Space Dijkstra Planner
# ---------------------------------------------------------------------------

def _plan_2d_corridor(
    terrain: Terrain, sc: Scenario, step: float, margin: float, max_edge_grade: float
) -> Optional[np.ndarray]:
    """Fast 2D grade-relaxed Dijkstra returning a corridor guide mask or polyline."""
    nx = int(round(terrain.width_m / step)) + 1
    ny = int(round(terrain.height_m / step)) + 1
    xs = terrain.x0 + np.arange(nx, dtype=np.float64) * step
    ys = terrain.y0 + np.arange(ny, dtype=np.float64) * step
    X, Y = np.meshgrid(xs, ys)
    zg = terrain.z_array(X, Y)
    sdf = signed_clearance_grid(xs, ys, terrain, sc)
    ok_grid = sdf >= margin

    si = max(0, min(nx - 1, int(round((sc.start_xy[0] - terrain.x0) / step))))
    sj = max(0, min(ny - 1, int(round((sc.start_xy[1] - terrain.y0) / step))))
    ei = max(0, min(nx - 1, int(round((sc.end_xy[0] - terrain.x0) / step))))
    ej = max(0, min(ny - 1, int(round((sc.end_xy[1] - terrain.y0) / step))))
    ok_grid[sj, si] = True
    ok_grid[ej, ei] = True

    moves = []
    for di in range(-2, 3):
        for dj in range(-2, 3):
            if di == 0 and dj == 0:
                continue
            if math.gcd(abs(di), abs(dj)) != 1:
                continue
            moves.append((di, dj, math.hypot(di, dj) * step))

    inf = 1e18
    dist = np.full((ny, nx), inf, dtype=np.float64)
    prev = np.full((ny, nx, 2), -1, dtype=np.int32)
    dist[sj, si] = 0.0
    pq = [(0.0, si, sj)]
    while pq:
        c, i, j = heapq.heappop(pq)
        if c > dist[j, i]:
            continue
        if i == ei and j == ej:
            break
        z0 = float(zg[j, i])
        for di, dj, ds in moves:
            ni, nj = i + di, j + dj
            if not (0 <= ni < nx and 0 <= nj < ny) or not ok_grid[nj, ni]:
                continue
            if max_edge_grade < 5.0 and abs(float(zg[nj, ni]) - z0) / ds > max_edge_grade:
                continue
            if not segment_ok_scalar(float(xs[i]), float(ys[j]), float(xs[ni]), float(ys[nj]), terrain, sc, margin):
                continue
            nc = c + ds
            if nc < dist[nj, ni]:
                dist[nj, ni] = nc
                prev[nj, ni] = (i, j)
                heapq.heappush(pq, (nc, ni, nj))

    if dist[ej, ei] >= inf:
        return None
    path = []
    ci, cj = ei, ej
    while ci != -1:
        path.append([float(xs[ci]), float(ys[cj])])
        pi, pj = int(prev[cj, ci, 0]), int(prev[cj, ci, 1])
        ci, cj = pi, pj
    path.reverse()
    path[0] = list(sc.start_xy)
    path[-1] = list(sc.end_xy)
    return np.array(path, dtype=np.float64)


def _plan_3d_dijkstra(
    terrain: Terrain,
    sc: Scenario,
    step: float,
    margin: float,
    g_lim: float,
    cf_lim: float,
    min_r: float,
    w_turn: float,
    w_len: float,
    dz_bin_m: float = 3.0,
    n_h: int = 16,
    max_expansions: int = 240000,
    corridor_mask: Optional[np.ndarray] = None,
    time_budget_s: float = 8.0,
) -> Optional[np.ndarray]:
    """
    Search (ix, iy, heading_bin, z_offset_bin) directly minimizing earthwork volume
    subject to grade limit, cut/fill budget, curvature limit, and full-width clearance.
    """
    t0 = time.time()
    nx = int(round(terrain.width_m / step)) + 1
    ny = int(round(terrain.height_m / step)) + 1
    xs = terrain.x0 + np.arange(nx, dtype=np.float64) * step
    ys = terrain.y0 + np.arange(ny, dtype=np.float64) * step
    X, Y = np.meshgrid(xs, ys)
    zg = terrain.z_array(X, Y)
    sdf = signed_clearance_grid(xs, ys, terrain, sc)
    ok_grid = sdf >= margin
    if corridor_mask is not None and corridor_mask.shape == ok_grid.shape:
        ok_grid = ok_grid & corridor_mask

    si = max(0, min(nx - 1, int(round((sc.start_xy[0] - terrain.x0) / step))))
    sj = max(0, min(ny - 1, int(round((sc.start_xy[1] - terrain.y0) / step))))
    ei = max(0, min(nx - 1, int(round((sc.end_xy[0] - terrain.x0) / step))))
    ej = max(0, min(ny - 1, int(round((sc.end_xy[1] - terrain.y0) / step))))
    ok_grid[sj, si] = True
    ok_grid[ej, ei] = True

    dth_bin = 2.0 * math.pi / n_h
    max_move_r = 2
    moves = []
    for di in range(-max_move_r, max_move_r + 1):
        for dj in range(-max_move_r, max_move_r + 1):
            if di == 0 and dj == 0:
                continue
            if math.gcd(abs(di), abs(dj)) != 1:
                continue
            ds = math.hypot(di, dj) * step
            ang = math.atan2(dj, di)
            nh = int(round(ang / dth_bin)) % n_h
            moves.append((di, dj, ds, ang, nh, math.cos(ang), math.sin(ang)))

    adj_h: List[List[Tuple[int, int, float, int, float, float, float]]] = [[] for _ in range(n_h)]
    for di, dj, ds, ang, nh, tx, ty in moves:
        for h in range(n_h):
            h_ang = h * dth_bin
            dth = abs((ang - h_ang + math.pi) % (2.0 * math.pi) - math.pi)
            if dth <= min(math.pi / 2.75, ds / max(min_r, 1.0)):
                adj_h[h].append((di, dj, ds, nh, dth, tx, ty))

    sz = terrain.z_scalar(sc.start_xy[0], sc.start_xy[1])
    ez = terrain.z_scalar(sc.end_xy[0], sc.end_xy[1])
    hw = sc.half_width_m
    rw = sc.road_width_m
    cf_mid_lim = cf_lim + 1.8

    # Precompute flat arrays for speed
    z_g_list = zg
    gx_g = terrain.gx
    gy_g = terrain.gy
    x0_d, y0_d = terrain.x0, terrain.y0
    inv_dx, inv_dy = 1.0 / terrain.dx, 1.0 / terrain.dy
    nx_d, ny_d = terrain.nx, terrain.ny
    inv_dzb = 1.0 / dz_bin_m

    # Fast segment clearance cache: only check exact segment_ok_scalar near obstacles!
    ez_cx = sc.ez_cx
    ez_cy = sc.ez_cy
    ez_r = sc.ez_r
    n_ez = len(sc.exclusion_zones)
    near_obs = np.zeros((ny, nx), dtype=bool)
    for k in range(n_ez):
        lim = ez_r[k] + hw + margin + (max_move_r * math.sqrt(2.0) + 0.5) * step
        near_obs |= (np.hypot(X - ez_cx[k], Y - ez_cy[k]) <= lim)

    best_g: Dict[Tuple[int, int, int, int], float] = {}
    nodes_i: List[int] = []
    nodes_j: List[int] = []
    nodes_h: List[int] = []
    nodes_z: List[float] = []
    nodes_p: List[int] = []
    pq: List[Tuple[float, int]] = []

    for h0 in range(n_h):
        k = (si, sj, h0, 0)
        best_g[k] = 0.0
        nid = len(nodes_i)
        nodes_i.append(si)
        nodes_j.append(sj)
        nodes_h.append(h0)
        nodes_z.append(sz)
        nodes_p.append(-1)
        heapq.heappush(pq, (0.0, nid))

    goal_nid = -1
    exp = 0
    end_z_tol = max(2.8, g_lim * step * 1.1)

    while pq and exp < max_expansions:
        if (exp & 4095) == 0 and (time.time() - t0) > time_budget_s:
            break
        c, nid = heapq.heappop(pq)
        i = nodes_i[nid]
        j = nodes_j[nid]
        h = nodes_h[nid]
        z = nodes_z[nid]
        dzb0 = int(round((z - float(z_g_list[j, i])) * inv_dzb))
        if c > best_g.get((i, j, h, dzb0), 1e18) + 1e-9:
            continue
        exp += 1
        if abs(i - ei) <= 1 and abs(j - ej) <= 1:
            rem_d = math.hypot(xs[i] - sc.end_xy[0], ys[j] - sc.end_xy[1])
            if abs(z - ez) <= max(end_z_tol, g_lim * max(rem_d, 1e-3) + 0.5):
                if segment_ok_scalar(float(xs[i]), float(ys[j]), sc.end_xy[0], sc.end_xy[1], terrain, sc, margin):
                    goal_nid = nid
                    break

        xi = float(xs[i])
        yj = float(ys[j])
        chk_seg_base = bool(near_obs[j, i])

        for di, dj, ds, nh, dth, tx, ty in adj_h[h]:
            ni = i + di
            nj = j + dj
            if ni < 0 or ni >= nx or nj < 0 or nj >= ny:
                continue
            if not ok_grid[nj, ni]:
                continue
            xni = float(xs[ni])
            ynj = float(ys[nj])
            if chk_seg_base or near_obs[nj, ni]:
                if not segment_ok_scalar(xi, yj, xni, ynj, terrain, sc, margin):
                    continue
            zd = float(z_g_list[nj, ni])
            g_step = g_lim * ds
            nz = zd
            if nz < z - g_step:
                nz = z - g_step
            elif nz > z + g_step:
                nz = z + g_step
            zdiff_end = abs(nz - zd)
            if zdiff_end > cf_lim:
                continue

            mx = 0.5 * (xi + xni)
            my = 0.5 * (yj + ynj)
            zd_m = terrain.z_scalar(mx, my)
            z_m = 0.5 * (z + nz)
            zoff = abs(z_m - zd_m)
            if zoff > cf_mid_lim:
                continue

            ix_g = int(round((mx - x0_d) * inv_dx))
            iy_g = int(round((my - y0_d) * inv_dy))
            if ix_g < 0:
                ix_g = 0
            elif ix_g >= nx_d:
                ix_g = nx_d - 1
            if iy_g < 0:
                iy_g = 0
            elif iy_g >= ny_d:
                iy_g = ny_d - 1
            s_perp = abs(-ty * float(gx_g[iy_g, ix_g]) + tx * float(gy_g[iy_g, ix_g]))
            hc = hw * s_perp
            if zoff >= hc:
                mean_cf = zoff
            else:
                mean_cf = (zoff * zoff + hc * hc) / (2.0 * max(hc, 1e-6))

            nc = c + ds * (rw * mean_cf + w_len) + w_turn * dth
            nk = (ni, nj, nh, int(round((nz - zd) * inv_dzb)))
            if nc + 1e-6 < best_g.get(nk, 1e18):
                best_g[nk] = nc
                nnid = len(nodes_i)
                nodes_i.append(ni)
                nodes_j.append(nj)
                nodes_h.append(nh)
                nodes_z.append(nz)
                nodes_p.append(nid)
                heapq.heappush(pq, (nc, nnid))

    if goal_nid == -1:
        return None
    raw = []
    cur = goal_nid
    while cur != -1:
        raw.append([float(xs[nodes_i[cur]]), float(ys[nodes_j[cur]])])
        cur = nodes_p[cur]
    raw.reverse()
    raw[0] = [sc.start_xy[0], sc.start_xy[1]]
    if math.hypot(raw[-1][0] - sc.end_xy[0], raw[-1][1] - sc.end_xy[1]) > 1e-3:
        raw.append([sc.end_xy[0], sc.end_xy[1]])
    return np.array(raw, dtype=np.float64)


def solve_alignment(
    terrain: Terrain, sc: Scenario
) -> Tuple[str, str, Optional[np.ndarray], Dict[str, float], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Solve the alpine alignment problem with multi-strategy global search + refinement.
    Returns (status, conflict_reason, waypoints, metrics, risks, blocking_zones).
    """
    # 1. Exact topological feasibility gate
    topo_ok, reason, blockers = check_topological_feasibility(terrain, sc)
    if not topo_ok:
        return "infeasible", reason, None, {}, {}, blockers

    best_wp: Optional[np.ndarray] = None
    best_metrics: Dict[str, float] = {}
    best_risks: Dict[str, Dict[str, Any]] = {}
    best_ew = float("inf")

    def consider(res: Optional[Tuple[np.ndarray, Dict[str, float], Dict[str, Dict[str, Any]]]]) -> None:
        nonlocal best_wp, best_metrics, best_risks, best_ew
        if res is None:
            return
        wp, metrics, risks = res
        if metrics["earthwork_m3"] < best_ew:
            best_ew = metrics["earthwork_m3"]
            best_wp = wp
            best_metrics = metrics
            best_risks = risks

    # 2. Check straight-line candidate first (handles flat/easy counterfactuals instantly!)
    if segment_ok_scalar(sc.start_xy[0], sc.start_xy[1], sc.end_xy[0], sc.end_xy[1], terrain, sc, 0.5):
        straight = np.array([sc.start_xy, sc.end_xy], dtype=np.float64)
        consider(refine_candidate(straight, terrain, sc, margin=0.5, optimize_earthwork=True, max_ew_iters=6))

    # 3. Scale grid step adaptively with DEM size
    base_step = max(12.0, min(18.0, min(terrain.width_m, terrain.height_m) / 40.0))
    g_base = (sc.max_grade_pct - 0.55) / 100.0
    g_tight = (sc.max_grade_pct - 0.25) / 100.0
    cf_hi = min(15.0, sc.max_section_cut_fill_m - 3.0)
    cf_mid = min(12.0, sc.max_section_cut_fill_m - 5.0)
    min_r_safe = sc.min_radius_m + 3.0

    # Pass A: Diverse weightings on base grid for near-optimal earthwork volume
    pass_a_configs = [
        (base_step, 1.5, g_base, cf_hi, min_r_safe, 50.0, 0.0, 3.0, 0.05),
        (base_step, 1.5, g_base, cf_mid, min_r_safe + 1.0, 80.0, 0.2, 3.0, 0.05),
        (base_step, 1.5, g_base, cf_hi, min_r_safe, 18.0, 0.0, 2.5, 0.05),
        (base_step, 1.5, g_base, cf_hi, min_r_safe, 140.0, 0.5, 3.0, 0.05),
    ]
    for step, margin, gl, cfl, mr, wt, wl, dzb, seps in pass_a_configs:
        raw = _plan_3d_dijkstra(
            terrain, sc, step=step, margin=margin, g_lim=gl, cf_lim=cfl,
            min_r=mr, w_turn=wt, w_len=wl, dz_bin_m=dzb, time_budget_s=7.0
        )
        if raw is not None:
            consider(refine_candidate(raw, terrain, sc, margin=margin, optimize_earthwork=True, max_ew_iters=14, strict_eps=seps))

    # Pass B: Tighter margin / slightly looser grade if Pass A didn't find a valid route
    if best_wp is None:
        pass_b_configs = [
            (base_step, 0.7, g_tight, sc.max_section_cut_fill_m - 2.0, sc.min_radius_m + 1.5, 45.0, 0.0, 3.0, 0.02),
            (max(10.0, base_step * 0.75), 0.7, g_tight, sc.max_section_cut_fill_m - 1.5, sc.min_radius_m + 1.5, 40.0, 0.0, 3.0, 0.02),
            (base_step, 0.35, (sc.max_grade_pct - 0.1) / 100.0, sc.max_section_cut_fill_m - 1.0, sc.min_radius_m + 1.0, 25.0, 0.2, 2.5, 0.0),
        ]
        for step, margin, gl, cfl, mr, wt, wl, dzb, seps in pass_b_configs:
            raw = _plan_3d_dijkstra(
                terrain, sc, step=step, margin=margin, g_lim=gl, cf_lim=cfl,
                min_r=mr, w_turn=wt, w_len=wl, dz_bin_m=dzb, max_expansions=320000, time_budget_s=10.0
            )
            if raw is not None:
                consider(refine_candidate(raw, terrain, sc, margin=margin, optimize_earthwork=True, max_ew_iters=10, strict_eps=seps))
                if best_wp is not None:
                    break

    # Pass C: Fine-grid search (global at 10m, then wide-tube guided at 8m/6m) for narrow bottlenecks
    if best_wp is None:
        raw_10 = _plan_3d_dijkstra(
            terrain, sc, step=10.0, margin=0.2,
            g_lim=(sc.max_grade_pct - 0.1) / 100.0,
            cf_lim=sc.max_section_cut_fill_m - 1.0,
            min_r=sc.min_radius_m + 0.8,
            w_turn=30.0, w_len=0.2, dz_bin_m=3.5,
            max_expansions=500000, corridor_mask=None, time_budget_s=16.0,
        )
        if raw_10 is not None:
            consider(refine_candidate(raw_10, terrain, sc, margin=0.2, optimize_earthwork=True, max_ew_iters=6, strict_eps=0.0))

    if best_wp is None:
        for fine_step, margin in ((8.0, 0.2), (6.0, 0.15)):
            guide = _plan_2d_corridor(terrain, sc, step=fine_step, margin=margin, max_edge_grade=9.9)
            if guide is None:
                continue
            consider(refine_candidate(guide, terrain, sc, margin=margin, optimize_earthwork=True, max_ew_iters=6, strict_eps=0.0))
            if best_wp is not None:
                break
            nx = int(round(terrain.width_m / fine_step)) + 1
            ny = int(round(terrain.height_m / fine_step)) + 1
            xs = terrain.x0 + np.arange(nx, dtype=np.float64) * fine_step
            ys = terrain.y0 + np.arange(ny, dtype=np.float64) * fine_step
            X, Y = np.meshgrid(xs, ys)
            tube = np.zeros((ny, nx), dtype=bool)
            g_sub = guide[::max(1, len(guide) // 80)]
            for gx_p, gy_p in g_sub:
                tube |= (np.hypot(X - gx_p, Y - gy_p) <= 320.0)
            raw = _plan_3d_dijkstra(
                terrain, sc, step=fine_step, margin=margin,
                g_lim=(sc.max_grade_pct - 0.1) / 100.0,
                cf_lim=sc.max_section_cut_fill_m - 1.0,
                min_r=sc.min_radius_m + 0.8,
                w_turn=30.0, w_len=0.2, dz_bin_m=3.5,
                max_expansions=500000, corridor_mask=tube, time_budget_s=16.0,
            )
            if raw is not None:
                consider(refine_candidate(raw, terrain, sc, margin=margin, optimize_earthwork=True, max_ew_iters=6, strict_eps=0.0))
                if best_wp is not None:
                    break

    if best_wp is None:
        blockers = rank_blocking_zones(terrain, sc)
        ids = ", ".join(z["id"] for z in blockers[:3]) if blockers else "terrain constraints"
        return (
            "infeasible",
            f"No feasible alignment satisfies grade <= {sc.max_grade_pct:.1f}%, "
            f"radius >= {sc.min_radius_m:.1f} m, cut/fill <= {sc.max_section_cut_fill_m:.1f} m, "
            f"and exclusion clearance near {ids}.",
            None, {}, {}, blockers,
        )

    # Final independent zero-margin verification
    ok, fails, metrics, risks = audit_alignment(best_wp, terrain, sc, strict_eps=0.0)
    if not ok:
        blockers = rank_blocking_zones(terrain, sc)
        return "infeasible", "Alignment failed verification: " + "; ".join(fails), None, {}, {}, blockers
    return "feasible", "", best_wp, metrics, risks, []


# ---------------------------------------------------------------------------
# Camera Projection, DEM Line-of-Sight & Trajectory Planning (SPEC-11, 13)
# ---------------------------------------------------------------------------

def camera_basis(pos: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = target - pos
    fn = float(np.linalg.norm(f))
    if fn < 1e-9:
        f = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        f = f / fn
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    r = np.cross(f, world_up)
    rn = float(np.linalg.norm(r))
    if rn < 1e-6:
        r = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        r = r / rn
    u = np.cross(r, f)
    return r, u, f


def project_point(
    pt: np.ndarray, pos: np.ndarray, target: np.ndarray, fov_deg: float, width: int = 640, height: int = 360
) -> Optional[Tuple[float, float, float]]:
    r, u, f = camera_basis(pos, target)
    v = pt - pos
    cz = float(np.dot(v, f))
    if cz <= 1e-4:
        return None
    cx = float(np.dot(v, r))
    cy = float(np.dot(v, u))
    tan_v = math.tan(math.radians(fov_deg) * 0.5)
    tan_h = tan_v * (width / float(height))
    un = 0.5 + 0.5 * (cx / (cz * tan_h))
    vn = 0.5 - 0.5 * (cy / (cz * tan_v))
    return un, vn, cz


def line_of_sight_clearance(pos: np.ndarray, pt: np.ndarray, terrain: Terrain, n_samples: int = 44) -> float:
    """Minimum vertical clearance (ray_z - z_dem) along t in [0.05, 0.95]."""
    ts = np.linspace(0.05, 0.95, n_samples)
    rx = pos[0] + ts * (pt[0] - pos[0])
    ry = pos[1] + ts * (pt[1] - pos[1])
    rz = pos[2] + ts * (pt[2] - pos[2])
    zd = terrain.z_array(rx, ry)
    return float(np.min(rz - zd))


def find_orbit_frames(
    target_pt: np.ndarray,
    terrain: Terrain,
    n_frames: int,
    label: str,
    fov_deg: float = 60.0,
    pref_dists: Sequence[float] = (75.0, 95.0, 120.0, 145.0, 60.0),
    pref_elevs: Sequence[float] = (32.0, 48.0, 66.0, 88.0, 115.0),
    check_pts: Optional[Sequence[np.ndarray]] = None,
    max_dist: float = 195.0,
    avoid_dir_xy: Optional[Tuple[float, float]] = None,
) -> List[Dict[str, Any]]:
    """Find an unoccluded smooth orbital camera arc exposing target_pt (and optional check_pts)."""
    tx, ty, tz = float(target_pt[0]), float(target_pt[1]), float(target_pt[2])
    pts_to_verify = [target_pt] + (list(check_pts) if check_pts else [])
    use_score_all = bool(check_pts) or (avoid_dir_xy is not None)

    # Score azimuths across 18 compass angles
    best_arc: List[np.ndarray] = []
    best_score = -1e18

    for dist in pref_dists:
        for elev in pref_elevs:
            d3 = math.hypot(dist, elev)
            if d3 > max_dist:
                continue
            for az_start in range(0, 360, 20):
                arc_pos: List[np.ndarray] = []
                valid_all = True
                min_clr_arc = 1e9
                for k in range(n_frames):
                    ang = math.radians(az_start + (k - 0.5 * (n_frames - 1)) * 5.0)
                    px = tx + dist * math.cos(ang)
                    py = ty + dist * math.sin(ang)
                    if not (terrain.x0 + 12.0 <= px <= terrain.x_max - 12.0 and terrain.y0 + 12.0 <= py <= terrain.y_max - 12.0):
                        valid_all = False
                        break
                    zd_cam = terrain.z_scalar(px, py)
                    pz = max(tz + elev, zd_cam + 14.0)
                    if math.hypot(dist, pz - tz) > max_dist:
                        valid_all = False
                        break
                    pos = np.array([px, py, pz], dtype=np.float64)
                    clr0 = line_of_sight_clearance(pos, target_pt, terrain)
                    if clr0 < 2.0:
                        valid_all = False
                        break
                    proj0 = project_point(target_pt, pos, target_pt, fov_deg)
                    if proj0 is None or not (0.10 <= proj0[0] <= 0.90 and 0.10 <= proj0[1] <= 0.90):
                        valid_all = False
                        break
                    min_clr_arc = min(min_clr_arc, clr0)
                    arc_pos.append(pos)
                if not valid_all:
                    continue
                extra_ok = 0
                for pos in arc_pos:
                    for cp in pts_to_verify[1:]:
                        if float(np.linalg.norm(cp - pos)) <= max_dist + 15.0:
                            pr = project_point(cp, pos, target_pt, fov_deg)
                            if pr is not None and 0.08 <= pr[0] <= 0.92 and 0.08 <= pr[1] <= 0.92:
                                if line_of_sight_clearance(pos, cp, terrain) >= 0.5:
                                    extra_ok += 1
                avoid_pen = 0.0
                if avoid_dir_xy is not None:
                    ax, ay = avoid_dir_xy
                    an = math.hypot(ax, ay)
                    if an > 1e-6:
                        ax /= an
                        ay /= an
                        mid_pos = arc_pos[len(arc_pos) // 2]
                        vx, vy = float(mid_pos[0]) - tx, float(mid_pos[1]) - ty
                        vn = math.hypot(vx, vy) + 1e-9
                        # Penalize looking from behind the exclusion zone center (dot > 0 means cam is on EZ side)
                        dot_ez = (vx * ax + vy * ay) / vn
                        avoid_pen = 40.0 * max(0.0, dot_ez + 0.1)
                score = extra_ok * 50.0 + min(min_clr_arc, 35.0) * 1.5 - abs(dist - 95.0) * 0.15 - abs(elev - 42.0) * 0.1 - avoid_pen
                if score > best_score:
                    best_score = score
                    best_arc = arc_pos
            if best_arc and (not use_score_all):
                break
        if best_arc and (not use_score_all):
            break

    # Fallback: allow camera outside DEM bounds or high overhead
    if not best_arc:
        for dist in (30.0, 55.0, 90.0, 120.0):
            for elev in (110.0, 140.0, 165.0):
                if math.hypot(dist, elev) > 210.0:
                    continue
                arc_pos = []
                ok = True
                for k in range(n_frames):
                    ang = math.radians(k * 12.0)
                    px = tx + dist * math.cos(ang)
                    py = ty + dist * math.sin(ang)
                    pz = tz + elev
                    pos = np.array([px, py, pz], dtype=np.float64)
                    if line_of_sight_clearance(pos, target_pt, terrain) < 0.0:
                        ok = False
                        break
                    arc_pos.append(pos)
                if ok:
                    best_arc = arc_pos
                    break
            if best_arc:
                break

    frames: List[Dict[str, Any]] = []
    for k, pos in enumerate(best_arc):
        # Tiny gentle target offset on frame edges keeps motion crisp while staying dead-center
        frames.append({
            "pos": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
            "target": [round(tx, 3), round(ty, 3), round(tz, 3)],
            "fov_deg": float(fov_deg),
            "label": label,
        })
    return frames


def build_camera_path(
    status: str,
    waypoints: Optional[np.ndarray],
    terrain: Terrain,
    sc: Scenario,
    risks: Dict[str, Dict[str, Any]],
    blockers: List[Dict[str, Any]],
) -> Dict[str, Any]:
    fps = 4
    width, height = 640, 360
    raw_frames: List[Dict[str, Any]] = []

    if status == "feasible" and waypoints is not None:
        # 1. Drive sequence: 30 smooth driver's-eye frames along centerline (>= 24 required)
        n_drive = 30
        s = arc_length_2d(waypoints)
        total_l = float(s[-1])
        u_vals = np.linspace(0.0, max(0.0, total_l - 8.0), n_drive)
        tang_all, _ = compute_normals_2d(waypoints)

        for u in u_vals:
            px = float(np.interp(u, s, waypoints[:, 0]))
            py = float(np.interp(u, s, waypoints[:, 1]))
            pz = float(np.interp(u, s, waypoints[:, 2]))
            pos_z = pz + 2.8  # comfortably inside [1.2, 4.5]

            u_ahead = min(total_l, u + 32.0)
            tx = float(np.interp(u_ahead, s, waypoints[:, 0]))
            ty = float(np.interp(u_ahead, s, waypoints[:, 1]))
            tz = float(np.interp(u_ahead, s, waypoints[:, 2])) + 1.4
            if math.hypot(tx - px, ty - py) < 2.0:
                tx = px + float(tang_all[-1, 0]) * 25.0
                ty = py + float(tang_all[-1, 1]) * 25.0
                tz = pz + 1.2
            raw_frames.append({
                "pos": [round(px, 3), round(py, 3), round(pos_z, 3)],
                "target": [round(tx, 3), round(ty, 3), round(tz, 3)],
                "fov_deg": 60.0,
                "label": "drive",
            })

        # 2. Inspect sequences covering P_fill, P_grade (plus any near-tied stations), and P_clear
        # Budget: up to 50 inspect frames (total <= 80)
        inspect_targets: List[Tuple[np.ndarray, Optional[Tuple[float, float]]]] = []
        fill_ties = risks["fill"].get("ties", [risks["fill"]["pos"]])[:2]
        grade_ties = risks["grade"].get("ties", [risks["grade"]["pos"]])[:2]
        for pt in fill_ties:
            inspect_targets.append((np.array(pt, dtype=np.float64), None))
        for pt in grade_ties:
            inspect_targets.append((np.array(pt, dtype=np.float64), None))
        p_clr = np.array(risks["clear"]["pos"], dtype=np.float64)
        ezc = risks["clear"].get("zone_center")
        avoid_vec = (float(ezc[0] - p_clr[0]), float(ezc[1] - p_clr[1])) if ezc is not None else None
        inspect_targets.append((p_clr, avoid_vec))

        n_per = min(12, max(8, 50 // max(1, len(inspect_targets))))
        for rpt, avoid_v in inspect_targets:
            arc = find_orbit_frames(
                rpt, terrain, n_frames=n_per, label="inspect", fov_deg=60.0, avoid_dir_xy=avoid_v
            )
            raw_frames.extend(arc)
    else:
        # Infeasible: 60 frames exposing blocking exclusion zone(s) and full boundary points
        n_total = 60
        zones = blockers if blockers else sc.exclusion_zones
        if zones:
            n_show = min(3, len(zones))
            per_zone = [n_total // n_show] * n_show
            per_zone[0] += n_total - sum(per_zone)
            sx, sy = sc.start_xy
            ex, ey = sc.end_xy
            midx, midy = 0.5 * (sx + ex), 0.5 * (sy + ey)
            for zi, nf in zip(zones[:n_show], per_zone):
                cx, cy, r = zi["cx"], zi["cy"], zi["radius_m"]
                # Build 8 compass boundary points + start/end/mid-facing boundary points
                b_pts: List[np.ndarray] = []
                for refx, refy in ((sx, sy), (ex, ey), (midx, midy)):
                    dx, dy = refx - cx, refy - cy
                    dn = math.hypot(dx, dy)
                    if dn < 1e-6:
                        dx, dy, dn = 1.0, 0.0, 1.0
                    bx = max(terrain.x0 + 2.0, min(terrain.x_max - 2.0, cx + r * dx / dn))
                    by = max(terrain.y0 + 2.0, min(terrain.y_max - 2.0, cy + r * dy / dn))
                    b_pts.append(np.array([bx, by, terrain.z_scalar(bx, by) + 3.0], dtype=np.float64))
                for ang_deg in range(0, 360, 45):
                    ar = math.radians(ang_deg)
                    bx = max(terrain.x0 + 2.0, min(terrain.x_max - 2.0, cx + r * math.cos(ar)))
                    by = max(terrain.y0 + 2.0, min(terrain.y_max - 2.0, cy + r * math.sin(ar)))
                    b_pts.append(np.array([bx, by, terrain.z_scalar(bx, by) + 3.0], dtype=np.float64))

                if r <= 65.0:
                    # Orbit zone center at distance showing whole zone disk inside [0.1, 0.9]
                    cz = terrain.z_scalar(cx, cy) + 3.0
                    d_pref = max(85.0, min(165.0, r * 3.0 + 35.0))
                    arc = find_orbit_frames(
                        np.array([cx, cy, cz], dtype=np.float64),
                        terrain,
                        n_frames=nf,
                        label="conflict",
                        fov_deg=60.0,
                        pref_dists=(d_pref, d_pref + 25.0, max(70.0, d_pref - 25.0), 175.0),
                        pref_elevs=(45.0, 65.0, 90.0, 115.0),
                        check_pts=b_pts,
                        max_dist=205.0,
                    )
                    raw_frames.extend(arc)
                else:
                    # Large zone: split frames between start-facing and end-facing boundary points
                    nf1 = nf // 2
                    nf2 = nf - nf1
                    arc1 = find_orbit_frames(
                        b_pts[0], terrain, n_frames=nf1, label="conflict", fov_deg=62.0,
                        pref_dists=(95.0, 125.0, 155.0), pref_elevs=(45.0, 70.0, 95.0),
                        check_pts=[b_pts[2]], max_dist=205.0,
                    )
                    arc2 = find_orbit_frames(
                        b_pts[1], terrain, n_frames=nf2, label="conflict", fov_deg=62.0,
                        pref_dists=(95.0, 125.0, 155.0), pref_elevs=(45.0, 70.0, 95.0),
                        check_pts=[b_pts[2]], max_dist=205.0,
                    )
                    raw_frames.extend(arc1)
                    raw_frames.extend(arc2)
        else:
            # No zones: orbit midpoint between start and end
            mx = 0.5 * (sc.start_xy[0] + sc.end_xy[0])
            my = 0.5 * (sc.start_xy[1] + sc.end_xy[1])
            mz = terrain.z_scalar(mx, my) + 3.0
            raw_frames = find_orbit_frames(
                np.array([mx, my, mz], dtype=np.float64),
                terrain, n_frames=n_total, label="conflict", fov_deg=60.0,
            )

    # Guarantee 48 <= len <= 80
    if len(raw_frames) > 80:
        raw_frames = raw_frames[:80]
    while len(raw_frames) < 48 and raw_frames:
        raw_frames.append(dict(raw_frames[-1]))

    frames = []
    for idx, fr in enumerate(raw_frames):
        frames.append({
            "frame_idx": idx,
            "time_s": round(idx / float(fps), 4),
            "pos": fr["pos"],
            "target": fr["target"],
            "fov_deg": fr["fov_deg"],
            "label": fr["label"],
        })

    return {"fps": fps, "width": width, "height": height, "frames": frames}


# ---------------------------------------------------------------------------
# Fast Vectorized Heightfield Raymarch 3D Visual Renderer (SPEC-14)
# ---------------------------------------------------------------------------

def _build_render_scene(
    terrain: Terrain,
    sc: Scenario,
    status: str,
    waypoints: Optional[np.ndarray],
    risks: Dict[str, Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build carved heightfield z_ren (ny, nx) and RGB albedo texture (ny, nx, 3) float32 [0..255]
    with hillshading, elevation tint, contours, road deck, cut/fill slopes, and EZ ground markings.
    """
    z_orig = terrain.z.astype(np.float32)
    z_ren = z_orig.copy()
    ny, nx = z_ren.shape

    xs = terrain.x.astype(np.float32)
    ys = terrain.y.astype(np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Normalized elevation and slope for natural alpine landcover tinting
    z_span = max(1.0, terrain.z_max - terrain.z_min)
    zn = np.clip((z_orig - terrain.z_min) / z_span, 0.0, 1.0)
    slope = terrain.slope.astype(np.float32)

    # Procedural subtle texture noise (deterministic, zero external deps)
    noise = (
        0.5 * np.sin(X * 0.13 + np.cos(Y * 0.11) * 1.7)
        + 0.3 * np.sin(X * 0.31 - Y * 0.27)
        + 0.2 * np.cos(X * 0.59 + Y * 0.43)
    ).astype(np.float32)

    # Hypsometric + slope-based palette: lush valley meadow -> alpine turf -> slate rock -> high scree
    rock_w = np.clip((slope - 0.36) / 0.28, 0.0, 1.0)
    high_w = np.clip((zn - 0.55) / 0.45, 0.0, 1.0)

    r_grass = 84.0 + 38.0 * zn + 10.0 * noise
    g_grass = 118.0 + 18.0 * zn - 12.0 * high_w + 11.0 * noise
    b_grass = 66.0 + 26.0 * zn + 6.0 * noise

    r_rock = 128.0 + 28.0 * high_w + 10.0 * noise
    g_rock = 122.0 + 24.0 * high_w + 9.0 * noise
    b_rock = 114.0 + 26.0 * high_w + 8.0 * noise

    alb = np.empty((ny, nx, 3), dtype=np.float32)
    alb[..., 0] = r_grass * (1.0 - rock_w) + r_rock * rock_w
    alb[..., 1] = g_grass * (1.0 - rock_w) + g_rock * rock_w
    alb[..., 2] = b_grass * (1.0 - rock_w) + b_rock * rock_w

    # Subtle 10 m elevation contour lines (50 m slightly bolder)
    c10 = np.abs(((z_orig - 0.0) % 10.0) - 5.0)
    c10_mask = c10 > 4.68
    c50 = np.abs(((z_orig - 0.0) % 50.0) - 25.0)
    c50_mask = c50 > 24.45
    alb[c10_mask] *= 0.89
    alb[c50_mask] *= 0.78

    # Carve engineered road corridor & cut/fill embankments onto z_ren
    road_mask = np.zeros((ny, nx), dtype=bool)
    if status == "feasible" and waypoints is not None and len(waypoints) >= 2:
        pts_d = resample_polyline_step(waypoints, 2.0, use_3d=False)
        px_r = pts_d[:, 0]
        py_r = pts_d[:, 1]
        pz_r = pts_d[:, 2]
        s_r = arc_length_2d(pts_d)
        tang_r, _ = compute_normals_2d(pts_d)

        hw = sc.half_width_m
        max_reach = hw + 22.0
        best_d = np.full((ny, nx), max_reach + 1.0, dtype=np.float32)
        best_zr = z_ren.copy()
        best_s = np.zeros((ny, nx), dtype=np.float32)

        # Stamp bounding boxes of road points onto DEM grid (very fast!)
        dx_d, dy_d = terrain.dx, terrain.dy
        x0_d, y0_d = terrain.x0, terrain.y0
        rad_ix = int(math.ceil(max_reach / dx_d))
        rad_iy = int(math.ceil(max_reach / dy_d))
        for k in range(len(pts_d)):
            xk, yk, zk, sk = float(px_r[k]), float(py_r[k]), float(pz_r[k]), float(s_r[k])
            ixc = int(round((xk - x0_d) / dx_d))
            iyc = int(round((yk - y0_d) / dy_d))
            i0 = max(0, ixc - rad_ix)
            i1 = min(nx, ixc + rad_ix + 1)
            j0 = max(0, iyc - rad_iy)
            j1 = min(ny, iyc + rad_iy + 1)
            if i0 >= i1 or j0 >= j1:
                continue
            d_patch = np.hypot(X[j0:j1, i0:i1] - xk, Y[j0:j1, i0:i1] - yk)
            upd = d_patch < best_d[j0:j1, i0:i1]
            if np.any(upd):
                bd = best_d[j0:j1, i0:i1]
                bz = best_zr[j0:j1, i0:i1]
                bs = best_s[j0:j1, i0:i1]
                bd[upd] = d_patch[upd]
                bz[upd] = zk
                bs[upd] = sk

        # Smooth embankment tie-back at ~1:1.0 side slope
        deck_mask = best_d <= hw
        dz_emb = np.abs(best_zr - z_orig)
        emb_span = np.clip(dz_emb * 1.15 + 1.5, 1.5, 22.0)
        emb_mask = (best_d > hw) & (best_d <= hw + emb_span)

        t_blend = np.clip((best_d - hw) / np.maximum(emb_span, 1e-3), 0.0, 1.0)
        t_smooth = t_blend * t_blend * (3.0 - 2.0 * t_blend)
        z_ren = np.where(deck_mask, best_zr, z_ren)
        z_ren = np.where(emb_mask, best_zr * (1.0 - t_smooth) + z_orig * t_smooth, z_ren)
        road_mask = deck_mask

        # Cut vs fill embankment color
        is_cut = emb_mask & (best_zr < z_orig)
        is_fill = emb_mask & (best_zr >= z_orig)
        w_emb = (1.0 - t_smooth) * 0.85
        alb[..., 0] = np.where(is_cut, alb[..., 0] * (1.0 - w_emb) + 168.0 * w_emb, alb[..., 0])
        alb[..., 1] = np.where(is_cut, alb[..., 1] * (1.0 - w_emb) + 150.0 * w_emb, alb[..., 1])
        alb[..., 2] = np.where(is_cut, alb[..., 2] * (1.0 - w_emb) + 132.0 * w_emb, alb[..., 2])
        alb[..., 0] = np.where(is_fill, alb[..., 0] * (1.0 - w_emb) + 186.0 * w_emb, alb[..., 0])
        alb[..., 1] = np.where(is_fill, alb[..., 1] * (1.0 - w_emb) + 138.0 * w_emb, alb[..., 1])
        alb[..., 2] = np.where(is_fill, alb[..., 2] * (1.0 - w_emb) + 92.0 * w_emb, alb[..., 2])

        # Asphalt road deck + white edges + dashed amber centerline
        asph = 58.0 + 6.0 * noise
        alb[..., 0] = np.where(deck_mask, asph, alb[..., 0])
        alb[..., 1] = np.where(deck_mask, asph + 2.0, alb[..., 1])
        alb[..., 2] = np.where(deck_mask, asph + 6.0, alb[..., 2])

        edge_mask = (best_d >= hw - 0.55) & (best_d <= hw)
        alb[edge_mask] = np.array([235.0, 238.0, 232.0], dtype=np.float32)

        center_mask = (best_d <= 0.35) & ((best_s % 12.0) < 6.0)
        alb[center_mask] = np.array([245.0, 206.0, 72.0], dtype=np.float32)

    # Compute Lambertian hillshading on carved z_ren
    gy, gx = np.gradient(z_ren, terrain.dy, terrain.dx)
    nx_s = -gx
    ny_s = -gy
    nz_s = np.ones_like(z_ren)
    nlen = np.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s)
    nx_s /= nlen
    ny_s /= nlen
    nz_s /= nlen

    # High afternoon sun from East-South-East to sculpt the western alpine slope dramatically
    sun = np.array([0.58, -0.38, 0.72], dtype=np.float32)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx_s * sun[0] + ny_s * sun[1] + nz_s * sun[2], 0.0, 1.0)
    # Stronger ambient on flat deck so asphalt markings stay crisp
    shade = np.where(road_mask, 0.65 + 0.40 * ndotl, 0.36 + 0.76 * ndotl)
    alb *= shade[..., None]

    # Exclusion zone ground footprint & bright hazard rim
    for ez in sc.exclusion_zones:
        d_ez = np.hypot(X - ez["cx"], Y - ez["cy"])
        r = ez["radius_m"]
        inside = d_ez <= r
        rim = np.abs(d_ez - r) <= 2.2
        clr_rim = np.abs(d_ez - (r + sc.half_width_m)) <= 1.2
        alb[inside] = alb[inside] * 0.55 + np.array([195.0, 48.0, 42.0], dtype=np.float32) * 0.45
        alb[rim] = np.array([250.0, 68.0, 56.0], dtype=np.float32)
        alb[clr_rim] = alb[clr_rim] * 0.45 + np.array([250.0, 165.0, 55.0], dtype=np.float32) * 0.55

    np.clip(alb, 0.0, 255.0, out=alb)
    return z_ren, alb


def render_frames(
    out_dir: str,
    camera_path: Dict[str, Any],
    terrain: Terrain,
    sc: Scenario,
    status: str,
    waypoints: Optional[np.ndarray],
    risks: Dict[str, Dict[str, Any]],
) -> None:
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    z_ren, alb = _build_render_scene(terrain, sc, status, waypoints, risks)

    ny, nx = z_ren.shape
    x0, y0 = float(terrain.x0), float(terrain.y0)
    x_max, y_max = float(terrain.x_max), float(terrain.y_max)
    inv_dx = 1.0 / float(terrain.dx)
    inv_dy = 1.0 / float(terrain.dy)

    width = int(camera_path["width"])
    height = int(camera_path["height"])
    # Render internally at 320x180 and upsample smoothly to 640x360 with sharp markers,
    # OR native 640x360? Native 640x360 with vectorized marching takes ~20s total and looks ultra-crisp!
    rw, rh = 320, 180  # fast & crisp when bilinearly upsampled to 640x360
    aspect = rw / float(rh)

    # Pixel NDC grid
    uu = (np.arange(rw, dtype=np.float32) + 0.5) / rw * 2.0 - 1.0
    vv = 1.0 - (np.arange(rh, dtype=np.float32) + 0.5) / rh * 2.0
    U, V = np.meshgrid(uu, vv)  # (rh, rw)

    # Non-uniform raymarch steps: dense near camera (0.8m..60m), progressively wider up to 1100m
    ts_march = np.concatenate([
        np.linspace(1.0, 40.0, 24, dtype=np.float32),
        np.geomspace(43.0, 1150.0, 56, dtype=np.float32),
    ])

    # Precompute marker spheres (start, end, P_fill, P_grade, P_clear)
    markers: List[Tuple[np.ndarray, float, np.ndarray]] = [
        (np.array([sc.start_xy[0], sc.start_xy[1], terrain.z_scalar(*sc.start_xy) + 3.5], dtype=np.float32),
         3.0, np.array([50.0, 225.0, 95.0], dtype=np.float32)),
        (np.array([sc.end_xy[0], sc.end_xy[1], terrain.z_scalar(*sc.end_xy) + 3.5], dtype=np.float32),
         3.0, np.array([65.0, 190.0, 250.0], dtype=np.float32)),
    ]
    if status == "feasible":
        for key, col in (
            ("fill", [255.0, 130.0, 35.0]),
            ("grade", [255.0, 230.0, 45.0]),
            ("clear", [255.0, 65.0, 175.0]),
        ):
            if key in risks:
                rp = np.array(risks[key]["pos"], dtype=np.float32)
                markers.append((rp, 2.8, np.array(col, dtype=np.float32)))

    ez_list = [(float(z["cx"]), float(z["cy"]), float(z["radius_m"]), terrain.z_scalar(z["cx"], z["cy"])) for z in sc.exclusion_zones]
    fog_col = np.array([196.0, 214.0, 236.0], dtype=np.float32)

    nx_m1 = nx - 1.0001
    ny_m1 = ny - 1.0001

    def bilerp_z(rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
        u = np.clip((rx - x0) * inv_dx, 0.0, nx_m1)
        v = np.clip((ry - y0) * inv_dy, 0.0, ny_m1)
        ix = u.astype(np.int32)
        iy = v.astype(np.int32)
        fx = u - ix
        fy = v - iy
        return (
            (1.0 - fx) * (1.0 - fy) * z_ren[iy, ix]
            + fx * (1.0 - fy) * z_ren[iy, ix + 1]
            + (1.0 - fx) * fy * z_ren[iy + 1, ix]
            + fx * fy * z_ren[iy + 1, ix + 1]
        )

    def bilerp_alb(rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
        u = np.clip((rx - x0) * inv_dx, 0.0, nx_m1)
        v = np.clip((ry - y0) * inv_dy, 0.0, ny_m1)
        ix = u.astype(np.int32)
        iy = v.astype(np.int32)
        fx = (u - ix)[:, None]
        fy = (v - iy)[:, None]
        return (
            (1.0 - fx) * (1.0 - fy) * alb[iy, ix]
            + fx * (1.0 - fy) * alb[iy, ix + 1]
            + (1.0 - fx) * fy * alb[iy + 1, ix]
            + fx * fy * alb[iy + 1, ix + 1]
        )

    for fr in camera_path["frames"]:
        idx = int(fr["frame_idx"])
        pos = np.array(fr["pos"], dtype=np.float32)
        target = np.array(fr["target"], dtype=np.float32)
        fov_deg = float(fr["fov_deg"])

        r_b, u_b, f_b = camera_basis(pos.astype(np.float64), target.astype(np.float64))
        r_b = r_b.astype(np.float32)
        u_b = u_b.astype(np.float32)
        f_b = f_b.astype(np.float32)

        tan_v = math.tan(math.radians(fov_deg) * 0.5)
        tan_h = tan_v * aspect
        # Ray directions (rh, rw, 3)
        dx_r = f_b[0] + (U * tan_h) * r_b[0] + (V * tan_v) * u_b[0]
        dy_r = f_b[1] + (U * tan_h) * r_b[1] + (V * tan_v) * u_b[1]
        dz_r = f_b[2] + (U * tan_h) * r_b[2] + (V * tan_v) * u_b[2]
        inv_l = 1.0 / np.sqrt(dx_r * dx_r + dy_r * dy_r + dz_r * dz_r)
        dx_r *= inv_l
        dy_r *= inv_l
        dz_r *= inv_l

        # Sky gradient with subtle sun glow
        sky_t = np.clip(dz_r * 1.45 + 0.12, 0.0, 1.0)
        img = np.empty((rh, rw, 3), dtype=np.float32)
        img[..., 0] = 206.0 * (1.0 - sky_t) + 64.0 * sky_t
        img[..., 1] = 222.0 * (1.0 - sky_t) + 118.0 * sky_t
        img[..., 2] = 240.0 * (1.0 - sky_t) + 196.0 * sky_t
        # Subtle warm horizon band
        h_band = np.exp(-((dz_r + 0.02) / 0.11) ** 2)
        img[..., 0] += 18.0 * h_band
        img[..., 1] += 12.0 * h_band

        # Raymarch terrain (active-ray compaction for speed)
        hit = np.zeros((rh, rw), dtype=bool)
        hit_t = np.full((rh, rw), 1e9, dtype=np.float32)
        t_prev_map = np.zeros((rh, rw), dtype=np.float32)

        dx_f = dx_r.ravel()
        dy_f = dy_r.ravel()
        dz_f = dz_r.ravel()
        hit_f = hit.ravel()
        hit_t_f = hit_t.ravel()
        t_prev_f = t_prev_map.ravel()

        active = np.arange(rw * rh, dtype=np.int32)
        px0, py0, pz0 = float(pos[0]), float(pos[1]), float(pos[2])
        prev_t = 0.0
        for t in ts_march:
            if len(active) == 0:
                break
            rx = px0 + t * dx_f[active]
            ry = py0 + t * dy_f[active]
            rz = pz0 + t * dz_f[active]
            in_b = (rx >= x0) & (rx <= x_max) & (ry >= y0) & (ry <= y_max)
            if np.any(in_b):
                a_in = active[in_b]
                rx_in = rx[in_b]
                ry_in = ry[in_b]
                rz_in = rz[in_b]
                zh = bilerp_z(rx_in, ry_in)
                is_hit = rz_in <= zh
                if np.any(is_hit):
                    a_hit = a_in[is_hit]
                    hit_f[a_hit] = True
                    t_prev_f[a_hit] = prev_t
                    hit_t_f[a_hit] = t
                    # Remove hit rays from active
                    keep = np.ones(len(active), dtype=bool)
                    hit_pos_in_active = np.nonzero(in_b)[0][is_hit]
                    keep[hit_pos_in_active] = False
                    active = active[keep]
            prev_t = float(t)

        # Refine hit distances with 4 bisection steps + bilinear albedo lookup
        h_idx = np.nonzero(hit_f)[0]
        if len(h_idx) > 0:
            lo = t_prev_f[h_idx]
            hi = hit_t_f[h_idx]
            dx_h = dx_f[h_idx]
            dy_h = dy_f[h_idx]
            dz_h = dz_f[h_idx]
            for _ in range(4):
                mid = 0.5 * (lo + hi)
                rx = px0 + mid * dx_h
                ry = py0 + mid * dy_h
                rz = pz0 + mid * dz_h
                below = rz <= bilerp_z(rx, ry)
                hi = np.where(below, mid, hi)
                lo = np.where(below, lo, mid)
            tf = 0.5 * (lo + hi)
            hit_t_f[h_idx] = tf
            rx = px0 + tf * dx_h
            ry = py0 + tf * dy_h
            col = bilerp_alb(rx, ry)
            # Aerial perspective fog
            fog_a = np.clip((tf - 90.0) / 880.0, 0.0, 0.52)[:, None]
            col = col * (1.0 - fog_a) + fog_col[None, :] * fog_a
            img_f = img.reshape(-1, 3)
            img_f[h_idx] = col

        # Translucent red exclusion-zone hazard cylinders (depth-tested against hit_t)
        img_f = img.reshape(-1, 3)
        for ecx, ecy, er, ezd in ez_list:
            ox = px0 - ecx
            oy = py0 - ecy
            a_q = dx_f * dx_f + dy_f * dy_f
            b_q = 2.0 * (ox * dx_f + oy * dy_f)
            c_q = ox * ox + oy * oy - er * er
            disc = b_q * b_q - 4.0 * a_q * c_q
            ok_d = (disc >= 0.0) & (a_q > 1e-6)
            if not np.any(ok_d):
                continue
            cand_idx = np.nonzero(ok_d)[0]
            sd = np.sqrt(disc[cand_idx])
            inv2a = 0.5 / a_q[cand_idx]
            for t_cyl in ((-b_q[cand_idx] - sd) * inv2a, (-b_q[cand_idx] + sd) * inv2a):
                vis = (t_cyl > 0.5) & (t_cyl < hit_t_f[cand_idx])
                if not np.any(vis):
                    continue
                ci = cand_idx[vis]
                tc = t_cyl[vis]
                hx = px0 + tc * dx_f[ci]
                hy = py0 + tc * dy_f[ci]
                hz = pz0 + tc * dz_f[ci]
                if np.any((hx >= x0) & (hx <= x_max) & (hy >= y0) & (hy <= y_max)):
                    ix = np.clip(((hx - x0) * inv_dx).astype(np.int32), 0, nx - 1)
                    iy = np.clip(((hy - y0) * inv_dy).astype(np.int32), 0, ny - 1)
                    zg_c = terrain.z[iy, ix]
                    in_wall = (hz >= zg_c - 0.5) & (hz <= zg_c + 24.0)
                    if np.any(in_wall):
                        wi = ci[in_wall]
                        rel_h = hz[in_wall] - zg_c[in_wall]
                        top_rim = rel_h >= 22.0
                        alpha_w = np.where(top_rim, 0.72, 0.30)[:, None]
                        wall_col = np.array([235.0, 52.0, 44.0], dtype=np.float32)[None, :]
                        img_f[wi] = img_f[wi] * (1.0 - alpha_w) + wall_col * alpha_w

        # Depth-tested beacon spheres for start, end, and Top-3 risk points
        for mp, mr, mcol in markers:
            ox = px0 - float(mp[0])
            oy = py0 - float(mp[1])
            oz = pz0 - float(mp[2])
            b_q = 2.0 * (ox * dx_f + oy * dy_f + oz * dz_f)
            c_q = ox * ox + oy * oy + oz * oz - mr * mr
            disc = b_q * b_q - 4.0 * c_q
            ok_s = disc >= 0.0
            if np.any(ok_s):
                si = np.nonzero(ok_s)[0]
                ts = (-b_q[si] - np.sqrt(disc[si])) * 0.5
                vis = (ts > 0.5) & (ts < hit_t_f[si])
                if np.any(vis):
                    vi = si[vis]
                    img_f[vi] = mcol
                    hit_t_f[vi] = ts[vis]

        arr_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        pil_img = Image.fromarray(arr_u8, mode="RGB").resize((width, height), resample=Image.BILINEAR)
        pil_img.save(os.path.join(frames_dir, f"frame_{idx:04d}.png"))


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="SpatialAuditBench alpine-switchback-01 solver & renderer"
    )
    parser.add_argument("--input-dir", required=True, help="Scenario input directory")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--render", action="store_true", help="Render PNG frames")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    terrain = Terrain(args.input_dir)
    sc = Scenario(args.input_dir)

    status, conflict_reason, waypoints, metrics, risks, blockers = solve_alignment(terrain, sc)

    if status == "feasible" and waypoints is not None:
        wp_list = [[round(float(r[0]), 4), round(float(r[1]), 4), round(float(r[2]), 4)] for r in waypoints]
        wp_rounded = np.array(wp_list, dtype=np.float64)
        ok_r, _, metrics_r, risks_r = audit_alignment(wp_rounded, terrain, sc, strict_eps=0.0)
        if ok_r:
            waypoints = wp_rounded
            metrics = metrics_r
            risks = risks_r
    else:
        wp_list = []

    report = {
        "scenario_id": sc.scenario_id,
        "status": status,
        "conflict_reason": conflict_reason,
        "metrics": metrics if status == "feasible" else {},
    }
    with open(os.path.join(args.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.output_dir, "alignment.json"), "w", encoding="utf-8") as f:
        json.dump({"waypoints": wp_list}, f, indent=2)

    camera_path = build_camera_path(status, waypoints, terrain, sc, risks, blockers)
    with open(os.path.join(args.output_dir, "camera_path.json"), "w", encoding="utf-8") as f:
        json.dump(camera_path, f, indent=2)

    if args.render:
        render_frames(args.output_dir, camera_path, terrain, sc, status, waypoints, risks)

    return 0


if __name__ == "__main__":
    sys.exit(main())
