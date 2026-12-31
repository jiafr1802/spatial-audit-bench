#!/usr/bin/env python3
"""
Oracle Reference Solution for SpatialAuditBench `alpine-switchback-01`.

General, zero-hardcoding solver & lightweight 3D perspective renderer:
1. Checks strict feasibility (endpoint exclusion & 2D corridor connectivity BFS).
2. Generates candidate smooth multi-switchback corridors respecting full-width exclusion zones,
   bounds, minimum curve radius (>=15m), non-adjacent clearance (>=14m), and terrain-hugging
   grade-clamped elevation profiles (|grade|<=10%, |d_grade|<=3pp, max_section_cut_fill<=12m).
3. Selects the lowest-earthwork valid alignment.
4. Synthesizes an unoccluded 2-act camera trajectory (drive along route + inspect Top-3 risk points).
5. When --render is given, renders crisp 640x360 3D perspective PNG frames (terrain contours,
   road ribbon, exclusion cylinder, and risk markers) in <1s using NumPy + PIL.
"""

import argparse
import collections
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


class DEM:
    def __init__(self, dem_dir: str):
        npz = np.load(os.path.join(dem_dir, "dem.npz"))
        self.z = npz["z"].astype(np.float64)
        with open(os.path.join(dem_dir, "dem_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.res = float(meta["resolution_m"])
        self.width_m = float(meta["width_m"])
        self.height_m = float(meta["height_m"])
        self.ny, self.nx = self.z.shape

    def in_bounds(self, x: np.ndarray, y: np.ndarray, margin: float = 0.0) -> bool:
        return bool(
            np.all(x >= margin)
            and np.all(x <= self.width_m - margin)
            and np.all(y >= margin)
            and np.all(y <= self.height_m - margin)
        )

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        fx = np.clip(xa / self.res, 0.0, self.nx - 1.000001)
        fy = np.clip(ya / self.res, 0.0, self.ny - 1.000001)
        ix = np.floor(fx).astype(np.int64)
        iy = np.floor(fy).astype(np.int64)
        dx = fx - ix
        dy = fy - iy
        return (
            self.z[iy, ix] * (1.0 - dx) * (1.0 - dy)
            + self.z[iy, ix + 1] * dx * (1.0 - dy)
            + self.z[iy + 1, ix] * (1.0 - dx) * dy
            + self.z[iy + 1, ix + 1] * dx * dy
        )


def point_to_segments_dist(px: float, py: float, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    v = p1 - p0
    w = np.array([px, py], dtype=np.float64) - p0
    seg_len2 = np.sum(v * v, axis=1)
    t = np.where(seg_len2 > 1e-12, np.sum(w * v, axis=1) / np.maximum(seg_len2, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = p0 + t[:, None] * v
    return np.hypot(proj[:, 0] - px, proj[:, 1] - py)


def segments_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> bool:
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1, d2 = cross(a1, a2, b1), cross(a1, a2, b2)
    d3, d4 = cross(b1, b2, a1), cross(b1, b2, a2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def check_topological_feasibility(dem: DEM, scenario: Dict[str, Any]) -> Tuple[bool, str]:
    """Check whether endpoints are clear and a 2D corridor exists between start and end."""
    half_w = float(scenario["road_width_m"]) / 2.0
    sx, sy = float(scenario["start_xy"][0]), float(scenario["start_xy"][1])
    ex, ey = float(scenario["end_xy"][0]), float(scenario["end_xy"][1])
    ezs = scenario.get("exclusion_zones", [])

    for ez in ezs:
        rad_eff = float(ez["radius_m"]) + half_w
        if math.hypot(sx - ez["cx"], sy - ez["cy"]) < rad_eff:
            return False, f"Start point ({sx:.1f}, {sy:.1f}) violates full-width clearance of {ez['id']} (required >= {rad_eff:.1f}m)."
        if math.hypot(ex - ez["cx"], ey - ez["cy"]) < rad_eff:
            return False, f"End point ({ex:.1f}, {ey:.1f}) violates full-width clearance of {ez['id']} (required >= {rad_eff:.1f}m)."

    # 2D grid BFS at 4m step to detect impassable valley barriers
    step = 4.0
    nx = int(dem.width_m / step) + 1
    ny = int(dem.height_m / step) + 1
    gx = np.arange(nx) * step
    gy = np.arange(ny) * step
    XX, YY = np.meshgrid(gx, gy)
    blocked = (XX < half_w) | (XX > dem.width_m - half_w) | (YY < half_w) | (YY > dem.height_m - half_w)
    for ez in ezs:
        rad_eff = float(ez["radius_m"]) + half_w
        blocked |= ((XX - float(ez["cx"])) ** 2 + (YY - float(ez["cy"])) ** 2) < (rad_eff ** 2)

    si, sj = int(round(sy / step)), int(round(sx / step))
    ei, ej = int(round(ey / step)), int(round(ex / step))
    if blocked[si, sj] or blocked[ei, ej]:
        return False, "Start or end corridor cell is blocked by exclusion zones or DEM boundary."

    vis = np.zeros_like(blocked, dtype=bool)
    q = collections.deque([(si, sj)])
    vis[si, sj] = True
    while q:
        r, c = q.popleft()
        if r == ei and c == ej:
            return True, ""
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < ny and 0 <= nc < nx and (not vis[nr, nc]) and (not blocked[nr, nc]):
                vis[nr, nc] = True
                q.append((nr, nc))
    return False, "Exclusion zones form a continuous impassable barrier separating start and end within DEM bounds."


def resample_xy(xy: np.ndarray, step_m: float = 5.0) -> np.ndarray:
    ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(cum[-1])
    if tot < 1e-6:
        return xy[:1].copy()
    n = max(3, int(round(tot / step_m)) + 1)
    s_new = np.linspace(0.0, tot, n)
    return np.column_stack([np.interp(s_new, cum, xy[:, 0]), np.interp(s_new, cum, xy[:, 1])])


def repel_and_smooth_xy(xy: np.ndarray, dem: DEM, ezs: List[Dict[str, Any]], half_w: float,
                        n_iters: int = 80, radius_margin: float = 5.0) -> np.ndarray:
    """Iteratively repel polyline from exclusion zones and smooth curvature while pinning endpoints."""
    p = resample_xy(xy, step_m=5.0)
    start_pt = p[0].copy()
    end_pt = p[-1].copy()
    margin = half_w + 6.0

    for it in range(n_iters):
        # Curvature smoothing (Laplacian with gentle weight)
        q = p.copy()
        w = 0.28 if it < n_iters - 15 else 0.18
        q[1:-1] = (1.0 - w) * p[1:-1] + 0.5 * w * (p[:-2] + p[2:])

        # Exclusion zone repulsion
        for ez in ezs:
            cx, cy = float(ez["cx"]), float(ez["cy"])
            req = float(ez["radius_m"]) + half_w + radius_margin
            dv = q[1:-1] - np.array([cx, cy])
            dist = np.hypot(dv[:, 0], dv[:, 1])
            mask = dist < req
            if np.any(mask):
                unit = dv[mask] / np.maximum(dist[mask, None], 1e-6)
                # Handle exact center coincidence
                zero_m = dist[mask] < 1e-4
                if np.any(zero_m):
                    unit[zero_m] = np.array([1.0, 0.0])
                q[1:-1][mask] = np.array([cx, cy]) + unit * (req + 0.5)

        # Boundary clamp
        q[1:-1, 0] = np.clip(q[1:-1, 0], margin, dem.width_m - margin)
        q[1:-1, 1] = np.clip(q[1:-1, 1], margin, dem.height_m - margin)
        q[0] = start_pt
        q[-1] = end_pt

        if it % 8 == 7:
            p = resample_xy(q, step_m=5.0)
            p[0] = start_pt
            p[-1] = end_pt
        else:
            p = q

    # Final hard projection outside exclusion zones + uniform 5m resample
    p = resample_xy(p, step_m=5.0)
    p[0] = start_pt
    p[-1] = end_pt
    for _ in range(15):
        changed = False
        for ez in ezs:
            cx, cy = float(ez["cx"]), float(ez["cy"])
            req = float(ez["radius_m"]) + half_w + 2.5
            dv = p[1:-1] - np.array([cx, cy])
            dist = np.hypot(dv[:, 0], dv[:, 1])
            mask = dist < req
            if np.any(mask):
                changed = True
                unit = dv[mask] / np.maximum(dist[mask, None], 1e-6)
                p[1:-1][mask] = np.array([cx, cy]) + unit * req
        if not changed:
            break
        # Light smoothing after push
        p[1:-1] = 0.7 * p[1:-1] + 0.15 * (p[:-2] + p[2:])
    p = resample_xy(p, step_m=5.0)
    p[0] = start_pt
    p[-1] = end_pt
    return p


def solve_smooth_z(xy: np.ndarray, dem: DEM, max_grade: float = 0.094, max_dg: float = 0.022) -> np.ndarray:
    """Terrain-hugging vertical profile with strict grade & vertical curvature clamping."""
    ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    z_dem = dem.sample(xy[:, 0], xy[:, 1])
    z = z_dem.copy()
    z0, z1 = float(z_dem[0]), float(z_dem[-1])

    for _ in range(240):
        # Pull gently toward terrain to minimize earthwork
        z[1:-1] = 0.92 * z[1:-1] + 0.08 * z_dem[1:-1]
        # Forward-backward grade clamp
        for i in range(len(z) - 1):
            lim = max_grade * ds[i]
            dz = z[i + 1] - z[i]
            if dz > lim:
                z[i + 1] = z[i] + lim
            elif dz < -lim:
                z[i + 1] = z[i] - lim
        z[-1] = z1
        for i in range(len(z) - 2, -1, -1):
            lim = max_grade * ds[i]
            dz = z[i + 1] - z[i]
            if dz > lim:
                z[i] = z[i + 1] - lim
            elif dz < -lim:
                z[i] = z[i + 1] + lim
        z[0] = z0

        # Vertical curvature smoothing (limits |grade[i+1] - grade[i]|)
        g = np.diff(z) / np.maximum(ds, 1e-6)
        dg = np.diff(g)
        if np.max(np.abs(dg)) > max_dg:
            # Smooth z locally where grade jump exceeds limit
            z_sm = z.copy()
            z_sm[1:-1] = 0.5 * z[1:-1] + 0.25 * (z[:-2] + z[2:])
            z = z_sm
            z[0], z[-1] = z0, z1

    # Final exact pass for grade & curvature safety
    for _ in range(120):
        g = np.diff(z) / np.maximum(ds, 1e-6)
        if np.max(np.abs(g)) <= max_grade + 1e-4 and np.max(np.abs(np.diff(g))) <= max_dg + 1e-4:
            break
        # Clamp grades then re-integrate with linear drift correction
        g = np.clip(g, -max_grade, max_grade)
        for _k in range(10):
            for i in range(len(g) - 1):
                diff = g[i + 1] - g[i]
                if diff > max_dg:
                    mid = 0.5 * (g[i] + g[i + 1])
                    g[i] = mid - 0.5 * max_dg
                    g[i + 1] = mid + 0.5 * max_dg
                elif diff < -max_dg:
                    mid = 0.5 * (g[i] + g[i + 1])
                    g[i] = mid + 0.5 * max_dg
                    g[i + 1] = mid - 0.5 * max_dg
            g = np.clip(g, -max_grade, max_grade)
        z_new = np.concatenate([[z0], z0 + np.cumsum(g * ds)])
        err = z1 - z_new[-1]
        if abs(err) > 1e-4:
            # Distribute drift proportionally to ds
            s_frac = np.concatenate([[0.0], np.cumsum(ds)]) / np.sum(ds)
            z_new += err * s_frac
        z = z_new
    z[0], z[-1] = z0, z1
    return z


def smooth2d_box(arr: np.ndarray, k: int = 20) -> np.ndarray:
    kern = np.ones(2 * k + 1, dtype=np.float64) / (2 * k + 1)
    tmp = np.apply_along_axis(lambda m: np.convolve(np.pad(m, k, mode="edge"), kern, mode="valid"), 1, arr)
    return np.apply_along_axis(lambda m: np.convolve(np.pad(m, k, mode="edge"), kern, mode="valid"), 0, tmp)


def build_monotonic_contour_switchback(dem: DEM, Z_mono: np.ndarray, climb_along_x: bool, x_inc_uphill: bool,
                                       start_xy: np.ndarray, end_xy: np.ndarray,
                                       n_legs: int, span_lo: float, span_hi: float,
                                       flip_dir: bool, turn_r: float = 26.0) -> np.ndarray:
    """Create semicircular contour-hugging switchback polyline aligned with real DEM contours."""
    sx, sy = float(start_xy[0]), float(start_xy[1])
    ex, ey = float(end_xy[0]), float(end_xy[1])
    z_s = float(dem.sample(sx, sy))
    z_e = float(dem.sample(ex, ey))
    dz = z_e - z_s
    xs_row = np.arange(0.0, dem.width_m + 1e-9, dem.res)
    ys_col = np.arange(0.0, dem.height_m + 1e-9, dem.res)

    def guide_coord(perp_val: float, z_tgt: float) -> float:
        if climb_along_x:
            iy = int(np.clip(round(perp_val / dem.res), 0, dem.ny - 1))
            row = Z_mono[iy, :]
            if x_inc_uphill:
                val = float(np.interp(z_tgt, row, xs_row))
            else:
                val = float(np.interp(z_tgt, row[::-1], xs_row[::-1]))
            return float(np.clip(val, 35.0, dem.width_m - 35.0))
        else:
            ix = int(np.clip(round(perp_val / dem.res), 0, dem.nx - 1))
            col = Z_mono[:, ix]
            if x_inc_uphill:
                val = float(np.interp(z_tgt, col, ys_col))
            else:
                val = float(np.interp(z_tgt, col[::-1], ys_col[::-1]))
            return float(np.clip(val, 35.0, dem.height_m - 35.0))

    leg_len = max(60.0, abs(span_hi - span_lo) - 2.0 * turn_r)
    turn_len = math.pi * turn_r
    seg_lens = []
    for k in range(n_legs):
        seg_lens.append(leg_len * (0.95 if k in (0, n_legs - 1) else 1.0))
        if k < n_legs - 1:
            seg_lens.append(turn_len)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)]) / sum(seg_lens)

    pts = []
    go_lo = not flip_dir
    si = 0
    s_main, s_perp = (sx, sy) if climb_along_x else (sy, sx)
    e_main, e_perp = (ex, ey) if climb_along_x else (ey, ex)
    uphill_sign = 1.0 if e_main > s_main else -1.0
    prev_out = s_main

    for k in range(n_legs):
        z0 = z_s + dz * cum[si]
        z1 = z_s + dz * cum[si + 1]
        si += 1
        p0 = s_perp if k == 0 else (span_hi - turn_r if go_lo else span_lo + turn_r)
        p1 = e_perp if k == n_legs - 1 else (span_lo + turn_r if go_lo else span_hi - turn_r)
        n_sub = 38
        for j in range(n_sub):
            t = j / float(n_sub - 1) if k == n_legs - 1 else j / float(n_sub)
            pv = p0 + t * (p1 - p0)
            zv = z0 + t * (z1 - z0)
            mv = guide_coord(pv, zv)
            if k == 0 and t < 0.25:
                w = t / 0.25
                mv = (1.0 - w) * s_main + w * mv
            elif k > 0 and t < 0.15:
                w = t / 0.15
                mv = (1.0 - w) * prev_out + w * mv
            if k == n_legs - 1 and t > 0.75:
                w = (t - 0.75) / 0.25
                mv = (1.0 - w) * mv + w * e_main
            pts.append([mv, pv] if climb_along_x else [pv, mv])

        if k < n_legs - 1:
            z_t1 = z_s + dz * cum[si + 1]
            si += 1
            m_in = pts[-1][0] if climb_along_x else pts[-1][1]
            m_g = guide_coord(p1, z_t1)
            if uphill_sign < 0:
                m_out = min(m_g, m_in - 2.0 * turn_r)
            else:
                m_out = max(m_g, m_in + 2.0 * turn_r)
            lim_m = (dem.width_m if climb_along_x else dem.height_m) - 30.0
            m_out = float(np.clip(m_out, 30.0, lim_m))
            cm = 0.5 * (m_in + m_out)
            rm = max(turn_r, 0.5 * abs(m_out - m_in))
            rp = turn_r
            for j in range(1, 16):
                u = j / 16.0
                if uphill_sign < 0:
                    ang = -math.pi * u if go_lo else math.pi * u
                else:
                    ang = math.pi + math.pi * u if go_lo else math.pi - math.pi * u
                am = cm + rm * math.cos(ang)
                ap = p1 + rp * math.sin(ang)
                pts.append([am, ap] if climb_along_x else [ap, am])
            prev_out = m_out
            go_lo = not go_lo
    return np.asarray(pts, dtype=np.float64)


def box_smooth_1d(arr: np.ndarray, k: int = 7) -> np.ndarray:
    kern = np.ones(2 * k + 1, dtype=np.float64) / (2 * k + 1)
    return np.column_stack([
        np.convolve(np.pad(arr[:, 0], k, mode="edge"), kern, mode="valid"),
        np.convolve(np.pad(arr[:, 1], k, mode="edge"), kern, mode="valid"),
    ])


def project_min_radius_heading(xy: np.ndarray, r_min: float = 17.2) -> np.ndarray:
    """Project unwrapped tangent heading onto |dtheta/ds| <= 1/r_min -> guarantees R >= r_min."""
    p = resample_xy(xy, step_m=5.0)
    start_pt, end_pt = p[0].copy(), p[-1].copy()
    dxy = np.diff(p, axis=0)
    ds = np.hypot(dxy[:, 0], dxy[:, 1])
    theta = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
    max_dt = float(np.mean(ds)) / r_min
    for _ in range(45):
        for i in range(len(theta) - 1):
            diff = theta[i + 1] - theta[i]
            if diff > max_dt:
                mid = 0.5 * (theta[i] + theta[i + 1])
                theta[i] = mid - 0.5 * max_dt
                theta[i + 1] = mid + 0.5 * max_dt
            elif diff < -max_dt:
                mid = 0.5 * (theta[i] + theta[i + 1])
                theta[i] = mid + 0.5 * max_dt
                theta[i + 1] = mid - 0.5 * max_dt
    steps = np.column_stack([ds * np.cos(theta), ds * np.sin(theta)])
    q = np.vstack([start_pt, start_pt + np.cumsum(steps, axis=0)])
    err = end_pt - q[-1]
    frac = np.linspace(0.0, 1.0, len(q))[:, None]
    q = q + err[None, :] * frac
    q = resample_xy(q, step_m=5.0)
    q[0] = start_pt
    q[-1] = end_pt
    return q


def optimize_xy_terrain_and_curvature(xy_init: np.ndarray, dem: DEM, gx_dem: np.ndarray, gy_dem: np.ndarray,
                                      ezs: List[Dict[str, Any]], half_w: float, r_target: float = 17.5) -> np.ndarray:
    """Low-frequency terrain-hug relaxation + exclusion repulsion + exact heading-rate curvature projection."""
    start_pt = xy_init[0].copy()
    end_pt = xy_init[-1].copy()
    xy = resample_xy(xy_init, step_m=5.0)
    xy[0] = start_pt
    xy[-1] = end_pt

    def sample_grad(pts_xy):
        fx = np.clip(pts_xy[:, 0] / dem.res, 0, dem.nx - 1).astype(int)
        fy = np.clip(pts_xy[:, 1] / dem.res, 0, dem.ny - 1).astype(int)
        return np.column_stack([gx_dem[fy, fx], gy_dem[fy, fx]])

    for _outer in range(9):
        z = solve_smooth_z(xy, dem, max_grade=0.095, max_dg=0.024)
        err_z = z - dem.sample(xy[:, 0], xy[:, 1])
        gxy = sample_grad(xy)
        g2 = np.sum(gxy * gxy, axis=1) + 0.12
        raw_step = np.clip((err_z / g2)[:, None] * gxy, -8.0, 8.0)
        sm_step = box_smooth_1d(raw_step, k=7)
        n = len(xy)
        taper = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 10.0, 0.0, 1.0)[:, None]
        xy[1:-1] += 0.42 * taper[1:-1] * sm_step[1:-1]
        for ez in ezs:
            dv = xy[1:-1] - np.array([float(ez["cx"]), float(ez["cy"])])
            dist = np.hypot(dv[:, 0], dv[:, 1])
            req = float(ez["radius_m"]) + half_w + 5.5
            m = dist < req
            if np.any(m):
                unit = dv[m] / np.maximum(dist[m, None], 1e-6)
                xy[1:-1][m] = np.array([float(ez["cx"]), float(ez["cy"])]) + unit * req
        xy[1:-1, 0] = np.clip(xy[1:-1, 0], 14.0, dem.width_m - 14.0)
        xy[1:-1, 1] = np.clip(xy[1:-1, 1], 14.0, dem.height_m - 14.0)
        xy = project_min_radius_heading(xy, r_min=r_target)

    # Final exclusion-clearance + curvature polish loop
    for _ in range(8):
        bad = False
        for ez in ezs:
            dv = xy[1:-1] - np.array([float(ez["cx"]), float(ez["cy"])])
            dist = np.hypot(dv[:, 0], dv[:, 1])
            req = float(ez["radius_m"]) + half_w + 3.5
            m = dist < req
            if np.any(m):
                bad = True
                unit = dv[m] / np.maximum(dist[m, None], 1e-6)
                xy[1:-1][m] = np.array([float(ez["cx"]), float(ez["cy"])]) + unit * (req + 1.0)
        if not bad:
            break
        xy[1:-1, 0] = np.clip(xy[1:-1, 0], 12.0, dem.width_m - 12.0)
        xy[1:-1, 1] = np.clip(xy[1:-1, 1], 12.0, dem.height_m - 12.0)
        xy = project_min_radius_heading(xy, r_min=max(16.2, r_target - 0.8))
    return xy


def compute_metrics_and_check(dem: DEM, scenario: Dict[str, Any], pts: np.ndarray) -> Tuple[bool, Dict[str, float], Dict[str, List[float]]]:
    """Exact mirror of SPEC-01..07 checks and earthwork calculation."""
    c = scenario["constraints"]
    road_w = float(scenario["road_width_m"])
    half_w = road_w / 2.0
    start_xy = np.asarray(scenario["start_xy"], dtype=np.float64)
    end_xy = np.asarray(scenario["end_xy"], dtype=np.float64)

    seg_ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    if float(np.min(seg_ds)) < float(c["waypoint_spacing_min_m"]) or float(np.max(seg_ds)) > float(c["waypoint_spacing_max_m"]):
        return False, {}, {}

    # Resample 5m
    cum = np.concatenate([[0.0], np.cumsum(seg_ds)])
    tot = float(cum[-1])
    n_st = max(2, int(round(tot / 5.0)) + 1)
    s_new = np.linspace(0.0, tot, n_st)
    resamp = np.column_stack([
        np.interp(s_new, cum, pts[:, 0]),
        np.interp(s_new, cum, pts[:, 1]),
        np.interp(s_new, cum, pts[:, 2]),
    ])
    tang = np.gradient(resamp[:, :2], axis=0)
    tn = np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)
    norm = np.column_stack([-tang[:, 1] / tn, tang[:, 0] / tn])
    offsets = np.linspace(-half_w, half_w, 15)
    sec_x = resamp[:, 0:1] + norm[:, 0:1] * offsets[None, :]
    sec_y = resamp[:, 1:2] + norm[:, 1:2] * offsets[None, :]

    if not (dem.in_bounds(sec_x, sec_y) and dem.in_bounds(pts[:, 0], pts[:, 1])):
        return False, {}, {}
    if np.hypot(pts[0, 0] - start_xy[0], pts[0, 1] - start_xy[1]) > 1.0 or np.hypot(pts[-1, 0] - end_xy[0], pts[-1, 1] - end_xy[1]) > 1.0:
        return False, {}, {}
    if abs(pts[0, 2] - float(dem.sample(start_xy[0], start_xy[1]))) > 0.5 or abs(pts[-1, 2] - float(dem.sample(end_xy[0], end_xy[1]))) > 0.5:
        return False, {}, {}

    # Self-intersection & non-adjacent separation
    n_seg = len(pts) - 1
    for i in range(n_seg):
        for j in range(i + 2, n_seg):
            if segments_intersect(pts[i, :2], pts[i + 1, :2], pts[j, :2], pts[j + 1, :2]):
                return False, {}, {}
    idx_gap = max(1, int(math.ceil(float(c["non_adjacent_arc_sep_m"]) / 5.0)))
    if len(resamp) > idx_gap:
        rxy = resamp[:, :2]
        for i in range(len(rxy) - idx_gap):
            if float(np.min(np.hypot(rxy[i + idx_gap :, 0] - rxy[i, 0], rxy[i + idx_gap :, 1] - rxy[i, 1]))) < float(c["min_non_adjacent_clearance_m"]):
                return False, {}, {}

    # Grades
    grades = (np.diff(pts[:, 2]) / np.maximum(seg_ds, 1e-9)) * 100.0
    max_g = float(np.max(np.abs(grades)))
    if max_g > float(c["max_grade_pct"]) - 0.05:
        return False, {}, {}
    g_diff = np.abs(np.diff(grades))
    max_dg = float(np.max(g_diff)) if len(g_diff) > 0 else 0.0
    worst_g_idx = int(np.argmax(g_diff)) + 1 if len(g_diff) > 0 else 0
    if max_dg > float(c["max_grade_change_pct"]) - 0.05:
        return False, {}, {}

    # Min radius on 5m resampled
    min_r = float("inf")
    rxy = resamp[:, :2]
    for i in range(1, len(rxy) - 1):
        v1, v2 = rxy[i] - rxy[i - 1], rxy[i + 1] - rxy[i]
        l1, l2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        ang = math.degrees(math.acos(np.clip(float(np.dot(v1, v2)) / (l1 * l2), -1.0, 1.0)))
        if ang <= 1.0:
            continue
        l3 = float(np.hypot(rxy[i + 1, 0] - rxy[i - 1, 0], rxy[i + 1, 1] - rxy[i - 1, 1]))
        area2 = abs((rxy[i, 0] - rxy[i - 1, 0]) * (rxy[i + 1, 1] - rxy[i - 1, 1]) - (rxy[i, 1] - rxy[i - 1, 1]) * (rxy[i + 1, 0] - rxy[i - 1, 0]))
        if area2 > 1e-9:
            min_r = min(min_r, (l1 * l2 * l3) / (2.0 * area2))
    if math.isinf(min_r):
        min_r = 9999.0
    if min_r < float(c["min_radius_m"]) + 0.5:
        return False, {}, {}

    # Exclusion zones
    min_clr = float("inf")
    worst_clr_pt = resamp[len(resamp) // 2].copy()
    p0, p1 = pts[:-1, :2], pts[1:, :2]
    for ez in scenario.get("exclusion_zones", []):
        cx, cy, rad = float(ez["cx"]), float(ez["cy"]), float(ez["radius_m"])
        dists = point_to_segments_dist(cx, cy, p0, p1)
        idx = int(np.argmin(dists))
        clr = float(dists[idx]) - (rad + half_w)
        if clr < min_clr:
            min_clr = clr
            a, b = pts[idx], pts[idx + 1]
            v = b[:2] - a[:2]
            t = float(np.clip(np.dot(np.array([cx, cy]) - a[:2], v) / max(float(np.dot(v, v)), 1e-12), 0.0, 1.0))
            worst_clr_pt = a + t * (b - a)
    if math.isinf(min_clr):
        min_clr = 999.0
    if min_clr < 0.2:
        return False, {}, {}

    # Cross-section cut/fill & earthwork
    z_sec = dem.sample(sec_x, sec_y)
    abs_diff = np.abs(resamp[:, 2:3] - z_sec)
    st_max = np.max(abs_diff, axis=1)
    max_cf = float(np.max(st_max))
    worst_fill_idx = int(np.argmax(st_max))
    if max_cf > float(c["max_section_cut_fill_m"]) - 0.1:
        return False, {}, {}

    st_area = np.mean(abs_diff, axis=1) * road_w
    earthwork = float(np.sum(0.5 * (st_area[:-1] + st_area[1:]) * np.diff(s_new)))
    length_m = float(np.sum(seg_ds))

    metrics = {
        "length_m": round(length_m, 2),
        "earthwork_m3": round(earthwork, 2),
        "max_grade_pct": round(max_g, 4),
        "max_grade_change_pct": round(max_dg, 4),
        "min_radius_m": round(min_r, 3),
        "min_clearance_m": round(min_clr, 3),
        "max_section_cut_fill_m": round(max_cf, 3),
    }
    def mk_risk(pt3):
        x, y, z_r = float(pt3[0]), float(pt3[1]), float(pt3[2])
        return [x, y, max(z_r, float(dem.sample(x, y))) + 1.5]

    risk_pts = {
        "P_fill": mk_risk(resamp[worst_fill_idx]),
        "P_grade": mk_risk(pts[worst_g_idx]),
        "P_clear": mk_risk(worst_clr_pt),
    }
    return True, metrics, risk_pts


def solve_alignment(dem: DEM, scenario: Dict[str, Any]) -> Tuple[Optional[np.ndarray], Dict[str, float], Dict[str, List[float]], str]:
    ok_topo, reason = check_topological_feasibility(dem, scenario)
    if not ok_topo:
        return None, {}, {}, reason

    start_xy = np.asarray(scenario["start_xy"], dtype=np.float64)
    end_xy = np.asarray(scenario["end_xy"], dtype=np.float64)
    ezs = scenario.get("exclusion_zones", [])
    half_w = float(scenario["road_width_m"]) / 2.0

    best_pts = None
    best_metrics: Dict[str, float] = {}
    best_risk: Dict[str, List[float]] = {}
    best_vol = float("inf")

    # Search diverse monotonic-contour semicircular switchback families (4..6 legs)
    gy_dem, gx_dem = np.gradient(dem.z, dem.res)
    climb_along_x = abs(float(np.mean(gx_dem))) >= abs(float(np.mean(gy_dem)))
    Z_guide = smooth2d_box(dem.z, k=20)
    if climb_along_x:
        x_inc_uphill = float(np.mean(gx_dem)) >= 0.0
        Z_mono = np.maximum.accumulate(Z_guide, axis=1) if x_inc_uphill else np.minimum.accumulate(Z_guide, axis=1)
        span_max = dem.height_m
    else:
        x_inc_uphill = float(np.mean(gy_dem)) >= 0.0
        Z_mono = np.maximum.accumulate(Z_guide, axis=0) if x_inc_uphill else np.minimum.accumulate(Z_guide, axis=0)
        span_max = dem.width_m

    spans = [
        (0.125 * span_max, 0.875 * span_max),
        (0.10 * span_max, 0.90 * span_max),
        (0.16 * span_max, 0.84 * span_max),
    ]
    candidates = []
    for n_legs in (5, 4, 6):
        for (s_lo, s_hi) in spans:
            for flip_dir in (False, True):
                for turn_r in (26.0, 22.0, 30.0):
                    candidates.append((n_legs, s_lo, s_hi, flip_dir, turn_r))

    for n_legs, s_lo, s_hi, flip_dir, turn_r in candidates:
        xy_init = build_monotonic_contour_switchback(
            dem, Z_mono, climb_along_x, x_inc_uphill, start_xy, end_xy, n_legs, s_lo, s_hi, flip_dir, turn_r
        )
        xy = optimize_xy_terrain_and_curvature(xy_init, dem, gx_dem, gy_dem, ezs, half_w)
        z = solve_smooth_z(xy, dem, max_grade=0.095, max_dg=0.024)
        pts = np.column_stack([xy[:, 0], xy[:, 1], z])
        valid, metrics, risk = compute_metrics_and_check(dem, scenario, pts)
        if valid and metrics["earthwork_m3"] < best_vol:
            best_vol = metrics["earthwork_m3"]
            best_pts = pts
            best_metrics = metrics
            best_risk = risk
            # Early exit once we have a strong low-earthwork valid alignment on a few candidates
            if best_vol < 35000.0 and len(candidates) > 6:
                break

    if best_pts is None:
        return None, {}, {}, "No geometrically feasible alignment found within grade, curvature, cross-section, and exclusion constraints."
    return best_pts, best_metrics, best_risk, ""


def find_unoccluded_orbit(dem: DEM, target_pt: np.ndarray, n_frames: int = 8,
                          radius_m: float = 70.0, elev_above: float = 42.0) -> List[Dict[str, Any]]:
    """Generate an elevated unoccluded camera orbit framing target_pt cleanly."""
    frames = []
    # Pick starting azimuth with best terrain clearance
    best_az0 = 0.0
    best_score = -1e9
    for az_deg in range(0, 360, 30):
        az = math.radians(az_deg)
        cx = float(np.clip(target_pt[0] + radius_m * math.cos(az), 15.0, dem.width_m - 15.0))
        cy = float(np.clip(target_pt[1] + radius_m * math.sin(az), 15.0, dem.height_m - 15.0))
        cz = max(float(dem.sample(cx, cy)), float(target_pt[2])) + elev_above
        cam = np.array([cx, cy, cz])
        ts = np.linspace(0.05, 0.95, 40)
        rays = cam[None, :] + ts[:, None] * (target_pt - cam)[None, :]
        clr = float(np.min(rays[:, 2] - dem.sample(rays[:, 0], rays[:, 1])))
        dist = float(np.linalg.norm(target_pt - cam))
        sc = clr - 0.02 * abs(dist - radius_m)
        if sc > best_score:
            best_score = sc
            best_az0 = az

    for k in range(n_frames):
        az = best_az0 + (k - n_frames / 2.0) * math.radians(6.0)
        cx = float(np.clip(target_pt[0] + radius_m * math.cos(az), 15.0, dem.width_m - 15.0))
        cy = float(np.clip(target_pt[1] + radius_m * math.sin(az), 15.0, dem.height_m - 15.0))
        cz = max(float(dem.sample(cx, cy)), float(target_pt[2])) + elev_above
        # Ensure ray unoccluded; lift camera if needed
        for _ in range(8):
            cam = np.array([cx, cy, cz])
            ts = np.linspace(0.05, 0.95, 40)
            rays = cam[None, :] + ts[:, None] * (target_pt - cam)[None, :]
            min_clr = float(np.min(rays[:, 2] - dem.sample(rays[:, 0], rays[:, 1])))
            if min_clr >= 2.0:
                break
            cz += 15.0
        frames.append({
            "pos": [round(cx, 2), round(cy, 2), round(cz, 2)],
            "target": [round(float(target_pt[0]), 2), round(float(target_pt[1]), 2), round(float(target_pt[2]), 2)],
            "fov_deg": 58.0,
        })
    return frames


def build_camera_path(dem: DEM, scenario: Dict[str, Any], pts: Optional[np.ndarray],
                      risk_pts: Dict[str, List[float]]) -> Dict[str, Any]:
    """Build 56-frame (14s @ 4fps) verifiable camera trajectory."""
    frames: List[Dict[str, Any]] = []
    if pts is not None:
        # Act 1: 32 driving frames along the recommended route (SPEC-11)
        idxs = np.linspace(0, len(pts) - 8, 32).astype(int)
        for idx in idxs:
            p = pts[idx]
            tgt = pts[min(idx + 6, len(pts) - 1)]
            frames.append({
                "pos": [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]) + 2.4, 2)],
                "target": [round(float(tgt[0]), 2), round(float(tgt[1]), 2), round(float(tgt[2]) + 1.5, 2)],
                "fov_deg": 62.0,
                "label": "drive",
            })
        # Act 2: 8 frames inspecting each of the Top-3 physical risk points (24 frames -> total 56 frames)
        for rk in ("P_fill", "P_grade", "P_clear"):
            orbit = find_unoccluded_orbit(dem, np.asarray(risk_pts[rk], dtype=np.float64), n_frames=8, radius_m=65.0, elev_above=45.0)
            for fr in orbit:
                fr["label"] = "inspect"
                frames.append(fr)
    else:
        # Infeasible run: 48 frames orbiting the primary blocking exclusion zone
        ezs = scenario.get("exclusion_zones", [])
        sx, sy = scenario["start_xy"]
        ex, ey = scenario["end_xy"]
        mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
        best_ez = min(ezs, key=lambda e: min(math.hypot(e["cx"] - sx, e["cy"] - sy), math.hypot(e["cx"] - ex, e["cy"] - ey), math.hypot(e["cx"] - mx, e["cy"] - my)))
        cx = float(np.clip(best_ez["cx"], 10.0, dem.width_m - 10.0))
        cy = float(np.clip(best_ez["cy"], 10.0, dem.height_m - 10.0))
        cz = float(dem.sample(cx, cy)) + 3.0
        orbit = find_unoccluded_orbit(dem, np.array([cx, cy, cz]), n_frames=48, radius_m=85.0, elev_above=55.0)
        for fr in orbit:
            fr["label"] = "conflict"
            frames.append(fr)

    for i, fr in enumerate(frames):
        fr["frame_idx"] = i
        fr["time_s"] = round(i / 4.0, 2)
    return {"fps": 4, "width": 640, "height": 360, "frames": frames}


def project_points(pts3d: np.ndarray, pos: np.ndarray, target: np.ndarray, fov_deg: float, w: int = 640, h: int = 360):
    fwd = target - pos
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / max(float(np.linalg.norm(right)), 1e-6)
    up = np.cross(right, fwd)

    d = pts3d - pos[None, :]
    z_cam = d @ fwd
    tan_v = math.tan(math.radians(fov_deg) / 2.0)
    tan_h = tan_v * (w / float(h))
    u = 0.5 + ((d @ right) / np.maximum(z_cam * tan_h, 1e-6)) * 0.5
    v = 0.5 - ((d @ up) / np.maximum(z_cam * tan_v, 1e-6)) * 0.5
    return u * w, v * h, z_cam


def render_frames(dem: DEM, scenario: Dict[str, Any], pts: Optional[np.ndarray],
                  risk_pts: Dict[str, List[float]], cam_data: Dict[str, Any], out_dir: str):
    """Fast deterministic 3D perspective software renderer (640x360 RGB PNGs via NumPy + PIL)."""
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    w, h = 640, 360

    # Pre-build coarse terrain grid lines (every 25m) for fast crisp 3D perspective terrain shading
    xs_grid = np.arange(0.0, dem.width_m + 1e-6, 25.0)
    ys_grid = np.arange(0.0, dem.height_m + 1e-6, 25.0)
    GX, GY = np.meshgrid(xs_grid, ys_grid)
    GZ = dem.sample(GX, GY)
    grid_pts = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()])
    ny_g, nx_g = GX.shape

    # Sky-to-alpine gradient background template
    yy = np.linspace(0.0, 1.0, h)[:, None]
    bg_arr = np.zeros((h, w, 3), dtype=np.uint8)
    bg_arr[:, :, 0] = np.clip(28 + 110 * (1.0 - yy) ** 1.4, 0, 255).astype(np.uint8)
    bg_arr[:, :, 1] = np.clip(44 + 135 * (1.0 - yy) ** 1.3, 0, 255).astype(np.uint8)
    bg_arr[:, :, 2] = np.clip(58 + 155 * (1.0 - yy) ** 1.1, 0, 255).astype(np.uint8)
    # Subtle ground horizon tint in bottom half
    bg_arr[h // 2 :, :, 0] = np.clip(38 + 30 * (yy[h // 2 :] - 0.5) * 2, 0, 255).astype(np.uint8)
    bg_arr[h // 2 :, :, 1] = np.clip(52 + 32 * (yy[h // 2 :] - 0.5) * 2, 0, 255).astype(np.uint8)
    bg_arr[h // 2 :, :, 2] = np.clip(46 + 22 * (yy[h // 2 :] - 0.5) * 2, 0, 255).astype(np.uint8)

    # Precompute exclusion zone rings
    ez_rings = []
    angs = np.linspace(0.0, 2.0 * math.pi, 37)
    for ez in scenario.get("exclusion_zones", []):
        rx = float(ez["cx"]) + float(ez["radius_m"]) * np.cos(angs)
        ry = float(ez["cy"]) + float(ez["radius_m"]) * np.sin(angs)
        rz = dem.sample(rx, ry) + 2.0
        ez_rings.append(np.column_stack([rx, ry, rz]))

    for fr in cam_data["frames"]:
        im = Image.fromarray(bg_arr.copy(), mode="RGB")
        draw = ImageDraw.Draw(im)
        pos = np.asarray(fr["pos"], dtype=np.float64)
        tgt = np.asarray(fr["target"], dtype=np.float64)
        fov = float(fr["fov_deg"])

        # Project terrain wireframe + elevation-colored mesh
        gu, gv, gz = project_points(grid_pts, pos, tgt, fov, w, h)
        gu = gu.reshape(ny_g, nx_g)
        gv = gv.reshape(ny_g, nx_g)
        gz = gz.reshape(ny_g, nx_g)

        for r in range(ny_g - 1):
            for c in range(nx_g - 1):
                if gz[r, c] > 4.0 and gz[r, c + 1] > 4.0 and gz[r + 1, c + 1] > 4.0 and gz[r + 1, c] > 4.0:
                    poly = [(gu[r, c], gv[r, c]), (gu[r, c + 1], gv[r, c + 1]), (gu[r + 1, c + 1], gv[r + 1, c + 1]), (gu[r + 1, c], gv[r + 1, c])]
                    if all(-100 <= x <= w + 100 and -100 <= y <= h + 100 for x, y in poly):
                        el_norm = np.clip((GZ[r, c] - 1400.0) / 260.0, 0.0, 1.0)
                        col = (int(55 + 95 * el_norm), int(85 + 80 * el_norm), int(65 + 75 * el_norm))
                        draw.polygon(poly, fill=col, outline=(36, 56, 52))

        # Draw exclusion zone red circles
        for ring in ez_rings:
            ru, rv, rz = project_points(ring, pos, tgt, fov, w, h)
            for k in range(len(ring) - 1):
                if rz[k] > 2.0 and rz[k + 1] > 2.0:
                    draw.line([(ru[k], rv[k]), (ru[k + 1], rv[k + 1])], fill=(235, 64, 52), width=3)

        # Draw road alignment centerline
        if pts is not None and len(pts) > 1:
            pu, pv, pz = project_points(pts + np.array([0.0, 0.0, 0.8]), pos, tgt, fov, w, h)
            for k in range(len(pts) - 1):
                if pz[k] > 1.5 and pz[k + 1] > 1.5:
                    draw.line([(pu[k], pv[k]), (pu[k + 1], pv[k + 1])], fill=(245, 195, 66), width=4)

        # Draw Top-K risk markers
        for rk, pt_l in risk_pts.items():
            rp = np.asarray([pt_l], dtype=np.float64)
            ru, rv, rz = project_points(rp, pos, tgt, fov, w, h)
            if rz[0] > 1.0 and 0 <= ru[0] <= w and 0 <= rv[0] <= h:
                x0, y0 = float(ru[0]), float(rv[0])
                draw.ellipse([x0 - 7, y0 - 7, x0 + 7, y0 + 7], fill=(255, 70, 70), outline=(255, 255, 255), width=2)

        # Minimal HUD bar
        draw.rectangle([10, 10, 290, 38], fill=(17, 39, 49))
        draw.text((18, 18), f"F{fr['frame_idx']:03d} | {fr['label'].upper()} | {scenario['scenario_id']}", fill=(230, 244, 241))
        im.save(os.path.join(frames_dir, f"frame_{fr['frame_idx']:04d}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    dem = DEM(args.input_dir)
    with open(os.path.join(args.input_dir, "scenario.json"), "r", encoding="utf-8") as f:
        scenario = json.load(f)

    pts, metrics, risk_pts, conflict_reason = solve_alignment(dem, scenario)
    status = "feasible" if pts is not None else "infeasible"

    report = {
        "scenario_id": scenario["scenario_id"],
        "status": status,
        "conflict_reason": conflict_reason,
        "metrics": metrics if pts is not None else {},
    }
    with open(os.path.join(args.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    alignment = {"waypoints": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in pts]} if pts is not None else {"waypoints": []}
    with open(os.path.join(args.output_dir, "alignment.json"), "w", encoding="utf-8") as f:
        json.dump(alignment, f)

    cam_data = build_camera_path(dem, scenario, pts, risk_pts)
    with open(os.path.join(args.output_dir, "camera_path.json"), "w", encoding="utf-8") as f:
        json.dump(cam_data, f, indent=2)

    if args.render:
        render_frames(dem, scenario, pts, risk_pts, cam_data, args.output_dir)


if __name__ == "__main__":
    main()
