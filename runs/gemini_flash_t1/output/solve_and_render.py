#!/usr/bin/env python3
"""
SpatialAuditBench Solver & Verifiable 3D Visual-Evidence Renderer
for Alpine Highway Alignment (`alpine-switchback-01`).

Uses only Python 3 standard library + numpy + PIL + matplotlib.
"""

import argparse
import heapq
import json
import math
import os
from collections import deque
import numpy as np
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# DEM & Geometry Helpers
# ---------------------------------------------------------------------------

class TerrainModel:
    def __init__(self, dem_npz_path, dem_meta):
        d = np.load(dem_npz_path)
        self.z_grid = d["z"].astype(np.float64)
        self.x_grid = d["x"].astype(np.float64)
        self.y_grid = d["y"].astype(np.float64)
        self.nx = len(self.x_grid)
        self.ny = len(self.y_grid)
        self.x0 = float(self.x_grid[0])
        self.y0 = float(self.y_grid[0])
        self.dx = float(self.x_grid[1] - self.x_grid[0])
        self.dy = float(self.y_grid[1] - self.y_grid[0])
        self.inv_dx = 1.0 / self.dx
        self.inv_dy = 1.0 / self.dy
        self.width_m = float(dem_meta["width_m"])
        self.height_m = float(dem_meta["height_m"])

        gy, gx = np.gradient(self.z_grid, self.dy, self.dx)
        self.gx_grid = gx
        self.gy_grid = gy
        self.z_list = self.z_grid.tolist()
        self.gx_list = gx.tolist()
        self.gy_list = gy.tolist()

    def z_and_grad_scalar(self, px, py):
        fx = (px - self.x0) * self.inv_dx
        if fx < 0.0:
            fx = 0.0
        elif fx > self.nx - 1.000001:
            fx = self.nx - 1.000001
        fy = (py - self.y0) * self.inv_dy
        if fy < 0.0:
            fy = 0.0
        elif fy > self.ny - 1.000001:
            fy = self.ny - 1.000001
        ix = int(fx)
        iy = int(fy)
        tx = fx - ix
        ty = fy - iy
        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty
        r0 = self.z_list[iy]
        r1 = self.z_list[iy + 1]
        zv = w00 * r0[ix] + w10 * r0[ix + 1] + w01 * r1[ix] + w11 * r1[ix + 1]
        gxr0 = self.gx_list[iy]
        gxr1 = self.gx_list[iy + 1]
        gxv = w00 * gxr0[ix] + w10 * gxr0[ix + 1] + w01 * gxr1[ix] + w11 * gxr1[ix + 1]
        gyr0 = self.gy_list[iy]
        gyr1 = self.gy_list[iy + 1]
        gyv = w00 * gyr0[ix] + w10 * gyr0[ix + 1] + w01 * gyr1[ix] + w11 * gyr1[ix + 1]
        return zv, gxv, gyv

    def z_vec(self, px, py):
        fx = np.clip((px - self.x0) * self.inv_dx, 0.0, self.nx - 1.000001)
        fy = np.clip((py - self.y0) * self.inv_dy, 0.0, self.ny - 1.000001)
        ix = np.floor(fx).astype(np.int64)
        iy = np.floor(fy).astype(np.int64)
        tx = fx - ix
        ty = fy - iy
        return (
            (1.0 - tx) * (1.0 - ty) * self.z_grid[iy, ix]
            + tx * (1.0 - ty) * self.z_grid[iy, ix + 1]
            + (1.0 - tx) * ty * self.z_grid[iy + 1, ix]
            + tx * ty * self.z_grid[iy + 1, ix + 1]
        )

    def grad_vec(self, px, py):
        fx = np.clip((px - self.x0) * self.inv_dx, 0.0, self.nx - 1.000001)
        fy = np.clip((py - self.y0) * self.inv_dy, 0.0, self.ny - 1.000001)
        ix = np.floor(fx).astype(np.int64)
        iy = np.floor(fy).astype(np.int64)
        tx = fx - ix
        ty = fy - iy
        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty
        gxv = (
            w00 * self.gx_grid[iy, ix]
            + w10 * self.gx_grid[iy, ix + 1]
            + w01 * self.gx_grid[iy + 1, ix]
            + w11 * self.gx_grid[iy + 1, ix + 1]
        )
        gyv = (
            w00 * self.gy_grid[iy, ix]
            + w10 * self.gy_grid[iy, ix + 1]
            + w01 * self.gy_grid[iy + 1, ix]
            + w11 * self.gy_grid[iy + 1, ix + 1]
        )
        return gxv, gyv


def point_to_segment_dist_sq(px, py, ax, ay, bx, by):
    vx = bx - ax
    vy = by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        dx = px - ax
        dy = py - ay
        return dx * dx + dy * dy
    t = ((px - ax) * vx + (py - ay) * vy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * vx
    cy = ay + t * vy
    dx = px - cx
    dy = py - cy
    return dx * dx + dy * dy


def segments_intersect_2d(p1x, p1y, p2x, p2y, q1x, q1y, q2x, q2y):
    if max(p1x, p2x) < min(q1x, q2x) or max(q1x, q2x) < min(p1x, p2x):
        return False
    if max(p1y, p2y) < min(q1y, q2y) or max(q1y, q2y) < min(p1y, p2y):
        return False

    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    o1 = orient(p1x, p1y, p2x, p2y, q1x, q1y)
    o2 = orient(p1x, p1y, p2x, p2y, q2x, q2y)
    o3 = orient(q1x, q1y, q2x, q2y, p1x, p1y)
    o4 = orient(q1x, q1y, q2x, q2y, p2x, p2y)

    if (o1 > 0 and o2 < 0 or o1 < 0 and o2 > 0) and (o3 > 0 and o4 < 0 or o3 < 0 and o4 > 0):
        return True
    eps = 1e-9

    def on_seg(ax, ay, bx, by, cx, cy):
        return (
            min(ax, bx) - eps <= cx <= max(ax, bx) + eps
            and min(ay, by) - eps <= cy <= max(ay, by) + eps
        )

    if abs(o1) <= eps and on_seg(p1x, p1y, p2x, p2y, q1x, q1y):
        return True
    if abs(o2) <= eps and on_seg(p1x, p1y, p2x, p2y, q2x, q2y):
        return True
    if abs(o3) <= eps and on_seg(q1x, q1y, q2x, q2y, p1x, p1y):
        return True
    if abs(o4) <= eps and on_seg(q1x, q1y, q2x, q2y, p2x, p2y):
        return True
    return False


# ---------------------------------------------------------------------------
# Banded Pentadiagonal Cholesky & ADMM Vertical Optimizer
# ---------------------------------------------------------------------------

def factor_banded_spd_bw2(A):
    n = A.shape[0]
    L0 = np.zeros(n, dtype=np.float64)
    L1 = np.zeros(n, dtype=np.float64)
    L2 = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i >= 2:
            L2[i] = A[i, i - 2] / L0[i - 2]
        if i >= 1:
            s1 = A[i, i - 1]
            if i >= 2:
                s1 -= L2[i] * L1[i - 1]
            L1[i] = s1 / L0[i - 1]
        s0 = A[i, i]
        if i >= 1:
            s0 -= L1[i] * L1[i]
        if i >= 2:
            s0 -= L2[i] * L2[i]
        L0[i] = math.sqrt(max(s0, 1e-12))
    return L0.tolist(), L1.tolist(), L2.tolist()


def solve_banded_bw2(L_lists, b_arr):
    L0, L1, L2 = L_lists
    n = len(b_arr)
    b = b_arr.tolist()
    y = [0.0] * n
    if n >= 1:
        y[0] = b[0] / L0[0]
    if n >= 2:
        y[1] = (b[1] - L1[1] * y[0]) / L0[1]
    for i in range(2, n):
        y[i] = (b[i] - L1[i] * y[i - 1] - L2[i] * y[i - 2]) / L0[i]
    x = [0.0] * n
    if n >= 1:
        x[n - 1] = y[n - 1] / L0[n - 1]
    if n >= 2:
        x[n - 2] = (y[n - 2] - L1[n - 1] * x[n - 1]) / L0[n - 2]
    for i in range(n - 3, -1, -1):
        x[i] = (y[i] - L1[i + 1] * x[i + 1] - L2[i + 2] * x[i + 2]) / L0[i]
    return np.array(x, dtype=np.float64)


def optimize_vertical_admm(
    ds, z_off, z_start, z_end,
    max_grade_lim=0.10, max_dg_lim=0.03, max_cf_lim=18.0,
    n_iter=350
):
    """
    Convex L1 earthwork minimization subject to grade, grade-change, and full-section cut/fill.
    """
    g_lim = max_grade_lim * 0.985
    dg_lim = max_dg_lim * 0.95
    cf_lim = max_cf_lim - 0.35

    M = len(ds)
    K = z_off.shape[1]
    z_lo = np.max(z_off, axis=1) - cf_lim
    z_hi = np.min(z_off, axis=1) + cf_lim
    z_lo[0] = z_hi[0] = z_start
    z_lo[M] = z_hi[M] = z_end
    if np.any(z_lo > z_hi + 1e-6):
        return None, False

    fwd_lo = np.empty(M + 1)
    fwd_hi = np.empty(M + 1)
    fwd_lo[0] = fwd_hi[0] = z_start
    for i in range(M):
        fwd_lo[i + 1] = max(z_lo[i + 1], fwd_lo[i] - g_lim * ds[i])
        fwd_hi[i + 1] = min(z_hi[i + 1], fwd_hi[i] + g_lim * ds[i])
        if fwd_lo[i + 1] > fwd_hi[i + 1] + 1e-6:
            return None, False
    if z_end < fwd_lo[M] - 1e-6 or z_end > fwd_hi[M] + 1e-6:
        return None, False

    bwd_lo = np.empty(M + 1)
    bwd_hi = np.empty(M + 1)
    bwd_lo[M] = bwd_hi[M] = z_end
    for i in range(M - 1, -1, -1):
        bwd_lo[i] = max(z_lo[i], bwd_lo[i + 1] - g_lim * ds[i])
        bwd_hi[i] = min(z_hi[i], bwd_hi[i + 1] + g_lim * ds[i])

    inv_ds = 1.0 / ds
    D_g = np.zeros((M, M + 1))
    idx_m = np.arange(M)
    D_g[idx_m, idx_m] = -inv_ds
    D_g[idx_m, idx_m + 1] = inv_ds
    D_2 = D_g[1:, :] - D_g[:-1, :]

    S_g = ds[:, None] * D_g
    S_2 = 5.0 * D_2
    S_gT = S_g.T
    S_2T = S_2.T

    rho_u = 0.8
    rho_g = 25.0
    rho_dg = 25.0

    H_full = rho_u * np.eye(M + 1) + rho_g * (S_gT @ S_g) + rho_dg * (S_2T @ S_2)
    L_band = factor_banded_spd_bw2(H_full[1:M, 1:M])
    H_0 = H_full[1:M, 0] * z_start + H_full[1:M, M] * z_end

    a_sorted = np.sort(z_off, axis=1)
    slopes = np.arange(-K, K + 1, 2, dtype=np.float64)

    env_lo = np.maximum(fwd_lo, bwd_lo)
    env_hi = np.minimum(fwd_hi, bwd_hi)
    z = np.clip(np.median(z_off, axis=1), env_lo, env_hi)
    z[0] = z_start
    z[M] = z_end

    u = z.copy()
    dz_lim = g_lim * ds
    dg_scaled_lim = 5.0 * dg_lim
    sg = np.clip(S_g @ z, -dz_lim, dz_lim)
    s2 = np.clip(S_2 @ z, -dg_scaled_lim, dg_scaled_lim)
    yu = np.zeros(M + 1)
    yg = np.zeros(M)
    ydg = np.zeros(M - 1)

    for _ in range(n_iter):
        rhs_full = rho_u * (u - yu) + rho_g * (S_gT @ (sg - yg)) + rho_dg * (S_2T @ (s2 - ydg))
        z[1:M] = solve_banded_bw2(L_band, rhs_full[1:M] - H_0)
        z[0] = z_start
        z[M] = z_end

        v = z + yu
        pts = np.concatenate([a_sorted, v[:, None] - slopes[None, :] / rho_u], axis=1)
        u = np.clip(np.partition(pts, K, axis=1)[:, K], z_lo, z_hi)

        gz = S_g @ z
        sg = np.clip(gz + yg, -dz_lim, dz_lim)
        dgz = S_2 @ z
        s2 = np.clip(dgz + ydg, -dg_scaled_lim, dg_scaled_lim)

        yu += z - u
        yg += gz - sg
        ydg += dgz - s2

    g_u = D_g @ z
    dg_u = D_2 @ z
    max_g = float(np.max(np.abs(g_u)))
    max_dg = float(np.max(np.abs(dg_u)))
    max_cf_val = float(np.max(np.abs(z[:, None] - z_off)))

    if max_g > max_grade_lim * 0.996 or max_dg > max_dg_lim * 0.996 or max_cf_val > max_cf_lim - 0.05:
        dz_lim2 = max_grade_lim * 0.975 * ds
        dg_lim2 = 5.0 * max_dg_lim * 0.93
        z_lo2 = np.max(z_off, axis=1) - (max_cf_lim - 0.5)
        z_hi2 = np.min(z_off, axis=1) + (max_cf_lim - 0.5)
        z_lo2[0] = z_hi2[0] = z_start
        z_lo2[M] = z_hi2[M] = z_end
        if np.all(z_lo2 <= z_hi2 + 1e-6):
            for _ in range(500):
                rhs_full = rho_u * (u - yu) + rho_g * (S_gT @ (sg - yg)) + rho_dg * (S_2T @ (s2 - ydg))
                z[1:M] = solve_banded_bw2(L_band, rhs_full[1:M] - H_0)
                z[0] = z_start
                z[M] = z_end
                v = z + yu
                pts = np.concatenate([a_sorted, v[:, None] - slopes[None, :] / rho_u], axis=1)
                u = np.clip(np.partition(pts, K, axis=1)[:, K], z_lo2, z_hi2)
                gz = S_g @ z
                sg = np.clip(gz + yg, -dz_lim2, dz_lim2)
                dgz = S_2 @ z
                s2 = np.clip(dgz + ydg, -dg_lim2, dg_lim2)
                yu += z - u
                yg += gz - sg
                ydg += dgz - s2
            g_u = D_g @ z
            dg_u = D_2 @ z
            max_g = float(np.max(np.abs(g_u)))
            max_dg = float(np.max(np.abs(dg_u)))
            max_cf_val = float(np.max(np.abs(z[:, None] - z_off)))

    feasible = (max_g <= max_grade_lim - 1e-4 and max_dg <= max_dg_lim - 1e-4 and max_cf_val <= max_cf_lim - 0.02)
    return z, feasible


# ---------------------------------------------------------------------------
# Topological Feasibility Pre-Check & Hybrid A* Planner
# ---------------------------------------------------------------------------

def check_2d_topology(tm, sx, sy, ex, ey, half_w, ezs):
    """
    Fast 2m-grid BFS checking endpoint validity and 2D corridor connectivity.
    Returns (ok, conflict_reason, blocking_ez_ids).
    """
    W, H = tm.width_m, tm.height_m
    if sx <= half_w or sx >= W - half_w or sy <= half_w or sy >= H - half_w:
        return False, f"Start point ({sx:.1f}, {sy:.1f}) violates DEM border clearance ({half_w:.1f} m).", []
    if ex <= half_w or ex >= W - half_w or ey <= half_w or ey >= H - half_w:
        return False, f"End point ({ex:.1f}, {ey:.1f}) violates DEM border clearance ({half_w:.1f} m).", []

    blocking_ids = []
    for ez in ezs:
        r_eff = ez["radius_m"] + half_w
        if (sx - ez["cx"]) ** 2 + (sy - ez["cy"]) ** 2 < r_eff * r_eff:
            return (
                False,
                f"Start point ({sx:.1f}, {sy:.1f}) lies inside exclusion zone {ez['id']} full-width clearance radius ({r_eff:.1f} m).",
                [ez["id"]],
            )
        if (ex - ez["cx"]) ** 2 + (ey - ez["cy"]) ** 2 < r_eff * r_eff:
            return (
                False,
                f"End point ({ex:.1f}, {ey:.1f}) lies inside exclusion zone {ez['id']} full-width clearance radius ({r_eff:.1f} m).",
                [ez["id"]],
            )

    # 2m-grid BFS
    res = 2.0
    gx_n = int(round(W / res)) + 1
    gy_n = int(round(H / res)) + 1
    xs = np.arange(gx_n) * res
    ys = np.arange(gy_n) * res
    XX, YY = np.meshgrid(xs, ys)

    blocked = (XX <= half_w + 0.02) | (XX >= W - half_w - 0.02) | (YY <= half_w + 0.02) | (YY >= H - half_w - 0.02)
    for ez in ezs:
        r_eff = ez["radius_m"] + half_w + 0.02
        blocked |= ((XX - ez["cx"]) ** 2 + (YY - ez["cy"]) ** 2) < (r_eff * r_eff)

    six = min(max(int(round(sx / res)), 0), gx_n - 1)
    siy = min(max(int(round(sy / res)), 0), gy_n - 1)
    eix = min(max(int(round(ex / res)), 0), gx_n - 1)
    eiy = min(max(int(round(ey / res)), 0), gy_n - 1)
    blocked[siy, six] = False
    blocked[eiy, eix] = False

    visited = np.zeros((gy_n, gx_n), dtype=bool)
    visited[siy, six] = True
    q = deque([(six, siy)])
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    reached = False
    while q:
        ix, iy = q.popleft()
        if ix == eix and iy == eiy:
            reached = True
            break
        for ddx, ddy in nbrs:
            nix, niy = ix + ddx, iy + ddy
            if 0 <= nix < gx_n and 0 <= niy < gy_n and not blocked[niy, nix] and not visited[niy, nix]:
                visited[niy, nix] = True
                q.append((nix, niy))

    if not reached:
        # Identify which exclusion zones touch the boundary of the visited component
        for ez in ezs:
            r_eff = ez["radius_m"] + half_w + 4.0
            near_vis = visited & (((XX - ez["cx"]) ** 2 + (YY - ez["cy"]) ** 2) <= r_eff * r_eff)
            if np.any(near_vis):
                blocking_ids.append(ez["id"])
        if not blocking_ids and ezs:
            blocking_ids = [ez["id"] for ez in ezs]
        reason = (
            f"No feasible 2D road corridor connects start ({sx:.1f}, {sy:.1f}) to end ({ex:.1f}, {ey:.1f}) "
            f"within DEM bounds while clearing exclusion zone(s) {', '.join(blocking_ids)}."
        )
        return False, reason, blocking_ids

    return True, "", []


def cs_dubins_connect(x, y, th, ex, ey, R=20.0):
    best = None
    for sign in (1.0, -1.0):
        cx = x - sign * R * math.sin(th)
        cy = y + sign * R * math.cos(th)
        dx = ex - cx
        dy = ey - cy
        D = math.hypot(dx, dy)
        if D < R + 1e-6:
            continue
        alpha = math.atan2(dy, dx)
        ang_start = math.atan2(y - cy, x - cx)
        beta = math.acos(R / D)
        phi = alpha - sign * beta
        dphi = (phi - ang_start) * sign
        while dphi < 0.0:
            dphi += 2.0 * math.pi
        while dphi >= 2.0 * math.pi:
            dphi -= 2.0 * math.pi
        if dphi > math.pi:
            continue
        arc_len = R * dphi
        line_len = math.sqrt(max(0.0, D * D - R * R))
        tot = arc_len + line_len
        if best is None or tot < best[0]:
            best = (tot, sign, cx, cy, ang_start, dphi, R, line_len)
    if best is None:
        return None
    _, sign, cx, cy, ang_start, dphi, R, line_len = best
    pts = []
    arc_len = R * dphi
    n_arc = max(1, int(math.ceil(arc_len / 5.0))) if arc_len > 0.5 else 0
    for k in range(1, n_arc + 1):
        ang = ang_start + sign * dphi * (k / n_arc)
        pts.append((cx + R * math.cos(ang), cy + R * math.sin(ang)))
    tp_x = cx + R * math.cos(ang_start + sign * dphi)
    tp_y = cy + R * math.sin(ang_start + sign * dphi)
    if line_len > 0.5:
        n_line = max(1, int(math.ceil(line_len / 5.0)))
        for k in range(1, n_line + 1):
            t = k / n_line
            pts.append((tp_x + t * (ex - tp_x), tp_y + t * (ey - tp_y)))
    else:
        if pts:
            pts[-1] = (ex, ey)
        else:
            pts.append((ex, ey))
    return pts, arc_len + line_len


def run_hybrid_astar(
    tm, sx, sy, ex, ey, half_w, rw, ezs,
    ds=15.0, n_theta=16, dthetas=(-2, -1, 0, 1, 2),
    cell_xy=18.0, cell_z=6.0, g_max=0.095, max_cf=15.0,
    w_len=5.0, w_ew=0.35, h_weight=1.35, margin=0.6,
    max_expansions=75000, reverse=False
):
    if reverse:
        sx, sy, ex, ey = ex, ey, sx, sy

    W, H = tm.width_m, tm.height_m
    ez_tuples = [(float(ez["cx"]), float(ez["cy"]), float(ez["radius_m"] + half_w + margin)) for ez in ezs]
    min_x, max_x = half_w + margin, W - half_w - margin
    min_y, max_y = half_w + margin, H - half_w - margin

    def is_pt_free(px, py):
        if px <= min_x or px >= max_x or py <= min_y or py >= max_y:
            return False
        for cx, cy, r_eff in ez_tuples:
            dx = px - cx
            dy = py - cy
            if dx * dx + dy * dy < r_eff * r_eff:
                return False
        return True

    sz, _, _ = tm.z_and_grad_scalar(sx, sy)
    ez_val, _, _ = tm.z_and_grad_scalar(ex, ey)

    # 2D Dijkstra obstacle distance from goal (ex, ey) on 4m grid
    res = 4.0
    gx_n = int(W / res) + 1
    gy_n = int(H / res) + 1
    dist2d = np.full((gy_n, gx_n), np.inf)
    eix = min(max(int(round(ex / res)), 0), gx_n - 1)
    eiy = min(max(int(round(ey / res)), 0), gy_n - 1)
    dist2d[eiy, eix] = 0.0
    pq_d = [(0.0, eix, eiy)]
    nbrs = [
        (-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
        (-1, -1, res * 1.41421356), (1, -1, res * 1.41421356),
        (-1, 1, res * 1.41421356), (1, 1, res * 1.41421356),
    ]
    while pq_d:
        dd, ix, iy = heapq.heappop(pq_d)
        if dd > dist2d[iy, ix]:
            continue
        for ddx, ddy, w in nbrs:
            nix, niy = ix + ddx, iy + ddy
            if 0 <= nix < gx_n and 0 <= niy < gy_n:
                if is_pt_free(nix * res, niy * res):
                    nd = dd + w
                    if nd < dist2d[niy, nix]:
                        dist2d[niy, nix] = nd
                        heapq.heappush(pq_d, (nd, nix, niy))

    d2d_list = dist2d.tolist()

    def get_d2d(px, py):
        ix = min(max(int(px / res + 0.5), 0), gx_n - 1)
        iy = min(max(int(py / res + 0.5), 0), gy_n - 1)
        d = d2d_list[iy][ix]
        return math.hypot(ex - px, ey - py) if math.isinf(d) else d

    sub_steps = max(2, int(round(ds / 5.0)))
    sub_ds = ds / sub_steps
    arc_table = {}
    for ith in range(n_theta):
        th0 = ith * (2.0 * math.pi / n_theta)
        for d_it in dthetas:
            dth = d_it * (2.0 * math.pi / n_theta)
            sub = []
            cx, cy, th = 0.0, 0.0, th0
            for _ in range(sub_steps):
                th_mid = th + 0.5 * (dth / sub_steps)
                cx += sub_ds * math.cos(th_mid)
                cy += sub_ds * math.sin(th_mid)
                th += dth / sub_steps
                sub.append((cx, cy, -math.sin(th_mid), math.cos(th_mid)))
            arc_table[(ith, d_it)] = (cx, cy, (ith + d_it) % n_theta, sub)

    nodes = []
    visited = {}
    pq = []
    h0 = w_len * (0.4 * get_d2d(sx, sy) + 0.6 * abs(ez_val - sz) / g_max)
    for ith in range(n_theta):
        idx = len(nodes)
        nodes.append((sx, sy, sz, ith, -1, 0.0, 0.0, 0))
        heapq.heappush(pq, (h_weight * h0, idx))

    goal_info = None
    expansions = 0
    sep_dist_sq = 16.5 ** 2

    while pq and expansions < max_expansions:
        _, idx = heapq.heappop(pq)
        x, y, z, ith, pid, g_cost, arc_len, _ = nodes[idx]
        if pid != -1:
            zd_cur, _, _ = tm.z_and_grad_scalar(x, y)
            k_chk = (int(x / cell_xy), int(y / cell_xy), ith, int(round((z - zd_cur) / cell_z)))
            if k_chk in visited and g_cost > visited[k_chk] + 1e-6:
                continue

        d_to_end = math.hypot(ex - x, ey - y)
        if d_to_end <= 45.0:
            th_cur = ith * (2.0 * math.pi / n_theta)
            res_cs = cs_dubins_connect(x, y, th_cur, ex, ey, R=18.5)
            if res_cs is not None:
                cs_pts, cs_len = res_cs
                if cs_len <= 70.0 and abs(ez_val - z) <= g_max * cs_len + 1.5:
                    if all(is_pt_free(px, py) for px, py in cs_pts):
                        goal_info = (idx, cs_pts)
                        break

        expansions += 1
        anc_xy = []
        cur = idx
        while cur != -1:
            ax, ay, _, _, apid, _, alen, _ = nodes[cur]
            if arc_len - alen >= 62.0:
                anc_xy.append((ax, ay))
            cur = apid

        for d_it in dthetas:
            dx_a, dy_a, nith, sub = arc_table[(ith, d_it)]
            nx_p = x + dx_a
            ny_p = y + dy_a
            if not is_pt_free(nx_p, ny_p):
                continue
            ok = True
            for sdx, sdy, _, _ in sub:
                if not is_pt_free(x + sdx, y + sdy):
                    ok = False
                    break
            if not ok:
                continue

            if anc_xy:
                sep_ok = True
                for ax, ay in anc_xy:
                    dx2 = nx_p - ax
                    dy2 = ny_p - ay
                    if dx2 * dx2 + dy2 * dy2 < sep_dist_sq:
                        sep_ok = False
                        break
                if not sep_ok:
                    continue

            zd_end, _, _ = tm.z_and_grad_scalar(nx_p, ny_p)
            z_lo = z - g_max * ds
            z_hi = z + g_max * ds
            z_hug = min(max(zd_end, z_lo), z_hi)
            cand_zs = [z_hug]
            if ez_val > z + 2.0 and z_hug < z_hi - 0.3:
                z_up = min(z_hi, zd_end + 4.0)
                if abs(z_up - z_hug) > 0.4:
                    cand_zs.append(z_up)
            elif ez_val < z - 2.0 and z_hug > z_lo + 0.3:
                z_dn = max(z_lo, zd_end - 4.0)
                if abs(z_dn - z_hug) > 0.4:
                    cand_zs.append(z_dn)

            for nz in cand_zs:
                step_ew = 0.0
                cf_ok = True
                for s_i in range(sub_steps):
                    sdx, sdy, nrx, nry = sub[s_i]
                    sz_road = z + (nz - z) * ((s_i + 1) / sub_steps)
                    zv, gxv, gyv = tm.z_and_grad_scalar(x + sdx, y + sdy)
                    cross_slope = abs(nrx * gxv + nry * gyv)
                    if abs(sz_road - zv) + half_w * cross_slope > max_cf:
                        cf_ok = False
                        break
                    dz_c = abs(sz_road - zv)
                    s_edge = half_w * cross_slope
                    if dz_c >= s_edge or s_edge <= 1e-6:
                        mean_d = dz_c
                    else:
                        mean_d = (dz_c * dz_c + s_edge * s_edge) / (2.0 * s_edge)
                    step_ew += mean_d * rw * sub_ds
                if not cf_ok:
                    continue

                ng = g_cost + w_ew * step_ew + w_len * ds + 1.2 * abs(d_it)
                key = (int(nx_p / cell_xy), int(ny_p / cell_xy), nith, int(round((nz - zd_end) / cell_z)))
                if key in visited and visited[key] <= ng:
                    continue
                visited[key] = ng
                d_rem = get_d2d(nx_p, ny_p)
                dz_rem = abs(ez_val - nz)
                l_rem = 0.4 * d_rem + 0.6 * (dz_rem / g_max)
                nidx = len(nodes)
                nodes.append((nx_p, ny_p, nz, nith, idx, ng, arc_len + ds, d_it))
                heapq.heappush(pq, (ng + h_weight * w_len * l_rem, nidx))

    if goal_info is None:
        return None

    idx, cs_pts = goal_info
    chain = []
    cur = idx
    while cur != -1:
        chain.append(nodes[cur])
        cur = nodes[cur][4]
    chain.reverse()

    dense_xy = [(sx, sy)]
    for k in range(1, len(chain)):
        px, py, _, ith_prev = chain[k - 1][:4]
        d_it = chain[k][7]
        _, _, _, sub = arc_table[(ith_prev, d_it)]
        for sdx, sdy, _, _ in sub:
            dense_xy.append((px + sdx, py + sdy))
    for px, py in cs_pts:
        dense_xy.append((px, py))

    if reverse:
        dense_xy.reverse()
    return np.array(dense_xy, dtype=np.float64)


# ---------------------------------------------------------------------------
# Resampling, Continuous Contour-Hugging & Independent Verifier
# ---------------------------------------------------------------------------

def resample_polyline_2d(xy, target_ds=5.0):
    diffs = np.diff(xy, axis=0)
    sl = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate([[True], sl > 1e-6])
    xy = xy[keep]
    diffs = np.diff(xy, axis=0)
    sl = np.hypot(diffs[:, 0], diffs[:, 1])
    cs = np.concatenate([[0.0], np.cumsum(sl)])
    tot = cs[-1]
    M = max(2, int(round(tot / target_ds)))
    sg = np.linspace(0.0, tot, M + 1)
    rx = np.interp(sg, cs, xy[:, 0])
    ry = np.interp(sg, cs, xy[:, 1])
    out = np.column_stack([rx, ry])
    out[0] = xy[0]
    out[-1] = xy[-1]
    return out


def compute_cross_sections(tm, xy, rw):
    diffs = np.diff(xy, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    tc = np.zeros_like(xy)
    tc[0] = diffs[0] / ds[0]
    tc[-1] = diffs[-1] / ds[-1]
    dc = xy[2:] - xy[:-2]
    tc[1:-1] = dc / np.hypot(dc[:, 0], dc[:, 1])[:, None]
    nrm = np.column_stack([-tc[:, 1], tc[:, 0]])
    offs = np.linspace(-rw * 0.5, rw * 0.5, 15)
    ox = xy[:, 0:1] + nrm[:, 0:1] * offs[None, :]
    oy = xy[:, 1:2] + nrm[:, 1:2] * offs[None, :]
    z_off = tm.z_vec(ox, oy)
    return ds, nrm, ox, oy, z_off


def verify_and_score_alignment(tm, waypoints, sx, sy, ex, ey, rw, ezs, constraints):
    """
    Exact independent verification of SPEC-01 through SPEC-08 & SPEC-12 metrics.
    Returns (passed, fail_reason, metrics_dict, risk_points_dict).
    """
    pts = np.asarray(waypoints, dtype=np.float64)
    if len(pts) < 3:
        return False, "Too few waypoints.", {}, {}

    c_grade = float(constraints.get("max_grade_pct", 10.0))
    c_dg = float(constraints.get("max_grade_change_pct", 3.0))
    c_rad = float(constraints.get("min_radius_m", 15.0))
    c_cf = float(constraints.get("max_section_cut_fill_m", 18.0))
    c_sep = float(constraints.get("min_non_adjacent_clearance_m", 14.0))
    c_arc_sep = float(constraints.get("non_adjacent_arc_sep_m", 80.0))
    c_ds_min = float(constraints.get("waypoint_spacing_min_m", 2.0))
    c_ds_max = float(constraints.get("waypoint_spacing_max_m", 10.0))

    # SPEC-01: endpoints
    z_s_dem = float(tm.z_vec(np.array([sx]), np.array([sy]))[0])
    z_e_dem = float(tm.z_vec(np.array([ex]), np.array([ey]))[0])
    if math.hypot(pts[0, 0] - sx, pts[0, 1] - sy) > 1.0 or abs(pts[0, 2] - z_s_dem) > 0.5:
        return False, "Start waypoint mismatch.", {}, {}
    if math.hypot(pts[-1, 0] - ex, pts[-1, 1] - ey) > 1.0 or abs(pts[-1, 2] - z_e_dem) > 0.5:
        return False, "End waypoint mismatch.", {}, {}

    # SPEC-02: spacing, zero self-intersection, non-adjacent separation
    xy = pts[:, :2]
    z = pts[:, 2]
    diffs = np.diff(xy, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    if float(np.min(ds)) < c_ds_min or float(np.max(ds)) > c_ds_max:
        return False, f"Waypoint spacing out of range: [{np.min(ds):.2f}, {np.max(ds):.2f}].", {}, {}

    n_seg = len(ds)
    for i in range(n_seg):
        p1x, p1y = xy[i]
        p2x, p2y = xy[i + 1]
        for j in range(i + 2, n_seg):
            if segments_intersect_2d(p1x, p1y, p2x, p2y, xy[j, 0], xy[j, 1], xy[j + 1, 0], xy[j + 1, 1]):
                return False, f"Self-intersection between segments {i} and {j}.", {}, {}

    cum_s_2d = np.concatenate([[0.0], np.cumsum(ds)])
    ds_3d = np.hypot(ds, np.diff(z))
    cum_s_3d = np.concatenate([[0.0], np.cumsum(ds_3d)])
    d2_mat = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=2)
    sep_mask = (np.abs(cum_s_2d[:, None] - cum_s_2d[None, :]) >= c_arc_sep - 2.0) | (
        np.abs(cum_s_3d[:, None] - cum_s_3d[None, :]) >= c_arc_sep - 2.0
    )
    if np.any(sep_mask):
        min_sep_xy = math.sqrt(float(np.min(d2_mat[sep_mask])))
        if min_sep_xy < c_sep:
            return False, f"Non-adjacent separation {min_sep_xy:.2f}m < {c_sep}m.", {}, {}

    # SPEC-03 & SPEC-04: grade and grade-change
    dz = np.diff(z)
    grades = (dz / ds) * 100.0
    max_grade_pct = float(np.max(np.abs(grades)))
    if max_grade_pct > c_grade:
        return False, f"Max grade {max_grade_pct:.2f}% > {c_grade}%.", {}, {}
    dg = np.abs(np.diff(grades))
    idx_max_dg = int(np.argmax(dg)) + 1
    max_dg_pct = float(np.max(dg))
    if max_dg_pct > c_dg:
        return False, f"Max grade change {max_dg_pct:.2f}% > {c_dg}%.", {}, {}

    # SPEC-06: full-width exclusion clearance
    min_clr = 1e9
    p_clear_xy = xy[0]
    p_clear_z = z[0]
    if ezs:
        for ez in ezs:
            cx, cy, r = float(ez["cx"]), float(ez["cy"]), float(ez["radius_m"])
            r_req = r + rw * 0.5
            for i in range(n_seg):
                d2 = point_to_segment_dist_sq(cx, cy, xy[i, 0], xy[i, 1], xy[i + 1, 0], xy[i + 1, 1])
                clr = math.sqrt(d2) - r_req
                if clr < min_clr:
                    min_clr = clr
                    # Closest point on segment i
                    vx, vy = xy[i + 1] - xy[i]
                    l2 = vx * vx + vy * vy
                    t = max(0.0, min(1.0, ((cx - xy[i, 0]) * vx + (cy - xy[i, 1]) * vy) / max(l2, 1e-12)))
                    p_clear_xy = xy[i] + t * (xy[i + 1] - xy[i])
                    p_clear_z = float(z[i] + t * (z[i + 1] - z[i]))
        if min_clr < 0.0:
            return False, f"Exclusion clearance {min_clr:.2f}m < 0.0m.", {}, {}
    else:
        min_clr = 999.0
        mid = len(xy) // 2
        p_clear_xy = xy[mid]
        p_clear_z = float(z[mid])

    # Resample uniformly at 5.0m (check both 2D & 3D arc-length resampled)
    def eval_resampled(cum_s_ref):
        tot = cum_s_ref[-1]
        n_st = max(2, int(round(tot / 5.0)))
        s_u = np.linspace(0.0, tot, n_st + 1)
        ux = np.interp(s_u, cum_s_ref, xy[:, 0])
        uy = np.interp(s_u, cum_s_ref, xy[:, 1])
        uz = np.interp(s_u, cum_s_ref, z)
        uxy = np.column_stack([ux, uy])

        min_r = 1e9
        for k in range(1, len(uxy) - 1):
            v1 = uxy[k] - uxy[k - 1]
            v2 = uxy[k + 1] - uxy[k]
            a = math.hypot(v1[0], v1[1])
            b = math.hypot(v2[0], v2[1])
            c = math.hypot(uxy[k + 1, 0] - uxy[k - 1, 0], uxy[k + 1, 1] - uxy[k - 1, 1])
            if a * b <= 1e-9:
                continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (a * b)))))
            if ang > 1.0:
                area2 = abs(v1[0] * v2[1] - v1[1] * v2[0])
                if area2 > 1e-9:
                    R = (a * b * c) / (2.0 * area2)
                    if R < min_r:
                        min_r = R

        uds, _, ox, oy, z_off = compute_cross_sections(tm, uxy, rw)
        in_bounds = (
            np.all(ox > 0.0)
            and np.all(ox < tm.width_m)
            and np.all(oy > 0.0)
            and np.all(oy < tm.height_m)
        )
        cf = np.abs(uz[:, None] - z_off)
        sec_max = np.max(cf, axis=1)
        idx_max_cf = int(np.argmax(sec_max))
        max_cf = float(sec_max[idx_max_cf])
        mean_cf = np.mean(cf, axis=1)
        ew = float(np.sum(0.5 * (mean_cf[:-1] + mean_cf[1:]) * rw * uds))
        return min_r, in_bounds, max_cf, ew, uxy[idx_max_cf], float(uz[idx_max_cf])

    min_r_2d, ib_2d, max_cf_2d, ew_2d, p_fill_xy, p_fill_z = eval_resampled(cum_s_2d)
    min_r_3d, ib_3d, max_cf_3d, ew_3d, _, _ = eval_resampled(cum_s_3d)
    min_r = min(min_r_2d, min_r_3d)
    max_cf = max(max_cf_2d, max_cf_3d)

    if not (ib_2d and ib_3d):
        return False, "Road cross-section touches or exits DEM boundary.", {}, {}
    if min_r < c_rad:
        return False, f"Min radius {min_r:.2f}m < {c_rad}m.", {}, {}
    if max_cf > c_cf:
        return False, f"Max section cut/fill {max_cf:.2f}m > {c_cf}m.", {}, {}

    metrics = {
        "length_m": float(round(float(cum_s_3d[-1]), 2)),
        "earthwork_m3": float(round(float(ew_2d), 2)),
        "max_grade_pct": float(round(max_grade_pct, 3)),
        "max_grade_change_pct": float(round(max_dg_pct, 3)),
        "min_radius_m": float(round(float(min(min_r_2d, 9999.0)), 2)),
        "min_clearance_m": float(round(float(min_clr), 2)),
        "max_section_cut_fill_m": float(round(max_cf_2d, 3)),
    }

    z_fill_dem = float(tm.z_vec(np.array([p_fill_xy[0]]), np.array([p_fill_xy[1]]))[0])
    z_grade_dem = float(tm.z_vec(np.array([xy[idx_max_dg, 0]]), np.array([xy[idx_max_dg, 1]]))[0])
    z_clear_dem = float(tm.z_vec(np.array([p_clear_xy[0]]), np.array([p_clear_xy[1]]))[0])

    risk_points = {
        "P_fill": [float(p_fill_xy[0]), float(p_fill_xy[1]), max(p_fill_z, z_fill_dem) + 1.5],
        "P_grade": [float(xy[idx_max_dg, 0]), float(xy[idx_max_dg, 1]), max(float(z[idx_max_dg]), z_grade_dem) + 1.5],
        "P_clear": [float(p_clear_xy[0]), float(p_clear_xy[1]), max(p_clear_z, z_clear_dem) + 1.5],
    }

    return True, "", metrics, risk_points


def relax_min_radius(xy, target_r=17.0, n_passes=15):
    pts = xy.copy()
    for _ in range(n_passes):
        changed = False
        for k in range(1, len(pts) - 1):
            v1 = pts[k] - pts[k - 1]
            v2 = pts[k + 1] - pts[k]
            a = math.hypot(v1[0], v1[1])
            b = math.hypot(v2[0], v2[1])
            c = math.hypot(pts[k + 1, 0] - pts[k - 1, 0], pts[k + 1, 1] - pts[k - 1, 1])
            if a * b <= 1e-9:
                continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (a * b)))))
            if ang > 1.0:
                area2 = abs(v1[0] * v2[1] - v1[1] * v2[0])
                if area2 > 1e-9 and (a * b * c) / (2.0 * area2) < target_r:
                    lap_k = 0.5 * (pts[k - 1] + pts[k + 1]) - pts[k]
                    pts[k] += 0.25 * lap_k
                    if k >= 2 and k <= len(pts) - 3:
                        pts[k - 1] -= 0.08 * lap_k
                        pts[k + 1] -= 0.08 * lap_k
                    changed = True
        if not changed:
            break
    return pts


def refine_alignment(tm, raw_xy, sx, sy, ex, ey, rw, ezs, constraints):
    """
    Resamples raw 2D alignment at ~5.0m, solves exact vertical profile,
    and performs lateral contour-hugging with strict feasibility preservation.
    """
    half_w = rw * 0.5
    c_grade = float(constraints.get("max_grade_pct", 10.0)) / 100.0
    c_dg = float(constraints.get("max_grade_change_pct", 3.0)) / 100.0
    c_cf = float(constraints.get("max_section_cut_fill_m", 18.0))
    c_rad = float(constraints.get("min_radius_m", 15.0))
    c_sep = float(constraints.get("min_non_adjacent_clearance_m", 14.0))

    rxy = resample_polyline_2d(raw_xy, target_ds=5.0)
    rxy = relax_min_radius(rxy, target_r=c_rad + 2.0, n_passes=15)
    rxy = resample_polyline_2d(rxy, target_ds=5.0)
    rxy[0] = [sx, sy]
    rxy[-1] = [ex, ey]
    M = len(rxy) - 1

    z_start = float(tm.z_vec(np.array([sx]), np.array([sy]))[0])
    z_end = float(tm.z_vec(np.array([ex]), np.array([ey]))[0])

    ds, nrm, ox, oy, z_off = compute_cross_sections(tm, rxy, rw)
    z_opt, feas = optimize_vertical_admm(ds, z_off, z_start, z_end, c_grade, c_dg, c_cf, n_iter=350)
    if not feas:
        return None

    def is_xy_valid(cand_xy):
        ds_c, _, ox_c, oy_c, z_off_c = compute_cross_sections(tm, cand_xy, rw)
        if np.min(ds_c) < 2.1 or np.max(ds_c) > 9.8:
            return False, None, None
        if not (np.all(ox_c > 0.1) and np.all(ox_c < tm.width_m - 0.1) and np.all(oy_c > 0.1) and np.all(oy_c < tm.height_m - 0.1)):
            return False, None, None
        # Check EZ clearance on segments
        for ez in ezs:
            cx, cy, r_req = float(ez["cx"]), float(ez["cy"]), float(ez["radius_m"] + half_w + 0.15)
            d2_pts = (cand_xy[:, 0] - cx) ** 2 + (cand_xy[:, 1] - cy) ** 2
            if np.min(d2_pts) < r_req * r_req:
                return False, None, None
            for i in range(len(cand_xy) - 1):
                if point_to_segment_dist_sq(cx, cy, cand_xy[i, 0], cand_xy[i, 1], cand_xy[i + 1, 0], cand_xy[i + 1, 1]) < r_req * r_req:
                    return False, None, None
        # Check min_R >= c_rad + 1.0
        for k in range(1, len(cand_xy) - 1):
            v1 = cand_xy[k] - cand_xy[k - 1]
            v2 = cand_xy[k + 1] - cand_xy[k]
            a = math.hypot(v1[0], v1[1])
            b = math.hypot(v2[0], v2[1])
            c = math.hypot(cand_xy[k + 1, 0] - cand_xy[k - 1, 0], cand_xy[k + 1, 1] - cand_xy[k - 1, 1])
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / max(a * b, 1e-9)))))
            if ang > 1.0:
                area2 = abs(v1[0] * v2[1] - v1[1] * v2[0])
                if area2 > 1e-9 and (a * b * c) / (2.0 * area2) < c_rad + 1.0:
                    return False, None, None
        # Check non-adjacent separation
        cum_s = np.concatenate([[0.0], np.cumsum(ds_c)])
        sep_mask = np.abs(cum_s[:, None] - cum_s[None, :]) >= 75.0
        if np.any(sep_mask):
            d2_mat = np.sum((cand_xy[:, None, :] - cand_xy[None, :, :]) ** 2, axis=2)
            if np.min(d2_mat[sep_mask]) < (c_sep + 0.6) ** 2:
                return False, None, None
        return True, ds_c, z_off_c

    mean_cf = np.mean(np.abs(z_opt[:, None] - z_off), axis=1)
    best_ew = float(np.sum(0.5 * (mean_cf[:-1] + mean_cf[1:]) * rw * ds))
    best_xy = rxy
    best_z = z_opt

    # Lateral contour-hugging loop with adaptive step backtracking
    alpha = 0.45
    for _ in range(10):
        ds, nrm, _, _, z_off = compute_cross_sections(tm, best_xy, rw)
        z_mean_t = np.mean(z_off, axis=1)
        err = best_z - z_mean_t
        gxv, gyv = tm.grad_vec(best_xy[:, 0], best_xy[:, 1])
        gn_dot = gxv * nrm[:, 0] + gyv * nrm[:, 1]
        step_n = (err * gn_dot) / (gn_dot * gn_dot + 0.04)
        step_n = np.clip(step_n, -2.5, 2.5)
        step_n[0] = step_n[-1] = 0.0

        local_r = np.full(len(best_xy), 1000.0)
        for k in range(1, len(best_xy) - 1):
            v1 = best_xy[k] - best_xy[k - 1]
            v2 = best_xy[k + 1] - best_xy[k]
            a = math.hypot(v1[0], v1[1])
            b = math.hypot(v2[0], v2[1])
            c = math.hypot(best_xy[k + 1, 0] - best_xy[k - 1, 0], best_xy[k + 1, 1] - best_xy[k - 1, 1])
            area2 = abs(v1[0] * v2[1] - v1[1] * v2[0])
            if area2 > 1e-6:
                local_r[k] = (a * b * c) / (2.0 * area2)
        damp = np.clip((local_r - (c_rad + 5.0)) / 14.0, 0.0, 1.0)
        step_n *= damp
        for _ in range(10):
            step_n[1:-1] = 0.25 * step_n[:-2] + 0.5 * step_n[1:-1] + 0.25 * step_n[2:]

        improved = False
        for scale in (alpha, alpha * 0.5, alpha * 0.25):
            cand_xy = best_xy + scale * step_n[:, None] * nrm
            cand_xy = relax_min_radius(cand_xy, target_r=c_rad + 2.0, n_passes=10)
            cand_xy = resample_polyline_2d(cand_xy, target_ds=5.0)
            cand_xy[0] = [sx, sy]
            cand_xy[-1] = [ex, ey]
            ok, ds_c, z_off_c = is_xy_valid(cand_xy)
            if not ok:
                continue
            z_c, feas_c = optimize_vertical_admm(ds_c, z_off_c, z_start, z_end, c_grade, c_dg, c_cf, n_iter=300)
            if not feas_c:
                continue
            mcf_c = np.mean(np.abs(z_c[:, None] - z_off_c), axis=1)
            ew_c = float(np.sum(0.5 * (mcf_c[:-1] + mcf_c[1:]) * rw * ds_c))
            if ew_c < best_ew - 5.0:
                best_xy = cand_xy
                best_z = z_c
                best_ew = ew_c
                improved = True
                break
        if not improved:
            break

    wpts = [[round(float(best_xy[i, 0]), 4), round(float(best_xy[i, 1]), 4), round(float(best_z[i]), 4)] for i in range(len(best_xy))]
    passed, _, metrics, risk_pts = verify_and_score_alignment(tm, wpts, sx, sy, ex, ey, rw, ezs, constraints)
    if not passed:
        return None
    return wpts, metrics, risk_pts


# ---------------------------------------------------------------------------
# Camera Path & Pinhole Visibility Verification (SPEC-11, SPEC-13)
# ---------------------------------------------------------------------------

def project_point(pos, target, fov_deg, P, W_img=640, H_img=360):
    pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    f = target - pos
    fn = np.linalg.norm(f)
    if fn < 1e-9:
        return None
    f /= fn
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    r = np.cross(f, up_w)
    rn = np.linalg.norm(r)
    if rn < 1e-9:
        return None
    r /= rn
    u = np.cross(r, f)

    d = P - pos
    z_cam = float(np.dot(d, f))
    if z_cam <= 0.1:
        return None
    x_cam = float(np.dot(d, r))
    y_cam = float(np.dot(d, u))
    tan_y = math.tan(math.radians(fov_deg) * 0.5)
    tan_x = tan_y * (W_img / H_img)
    u_norm = 0.5 + 0.5 * (x_cam / (z_cam * tan_x))
    v_norm = 0.5 - 0.5 * (y_cam / (z_cam * tan_y))
    return u_norm, v_norm, float(np.linalg.norm(d))


def has_unoccluded_los(tm, pos, P):
    ts = np.linspace(0.05, 0.95, 40)
    rx = pos[0] + ts * (P[0] - pos[0])
    ry = pos[1] + ts * (P[1] - pos[1])
    rz = pos[2] + ts * (P[2] - pos[2])
    z_terrain = tm.z_vec(rx, ry)
    return bool(np.all(rz >= z_terrain - 1.0))


def find_inspect_arc(tm, target_pts, n_frames=10, fov_deg=58.0, dists=(65.0, 90.0, 120.0, 150.0), dzs=(40.0, 65.0, 90.0, 115.0)):
    """
    Find a smooth n_frames camera arc keeping ALL points in target_pts inside [0.08, 0.92]^2,
    at distance <= 210m, and unoccluded by the DEM.
    """
    center = np.mean(np.asarray(target_pts, dtype=np.float64), axis=0)
    # Prefer azimuths that look from lower/flatter side or sweep smoothly
    for dist in dists:
        for dz in dzs:
            for az0_deg in range(0, 360, 30):
                frames_ok = []
                valid = True
                for fi in range(n_frames):
                    az = math.radians(az0_deg + (fi - (n_frames - 1) * 0.5) * 4.5)
                    px = center[0] + dist * math.cos(az)
                    py = center[1] + dist * math.sin(az)
                    # Keep camera slightly inside or near DEM
                    px = min(max(px, -20.0), tm.width_m + 20.0)
                    py = min(max(py, -20.0), tm.height_m + 20.0)
                    z_dem_cam = float(tm.z_vec(np.array([px]), np.array([py]))[0])
                    pz = max(center[2] + dz, z_dem_cam + 8.0)
                    pos = np.array([px, py, pz], dtype=np.float64)
                    # Check all target points
                    for pt in target_pts:
                        proj = project_point(pos, center, fov_deg, pt)
                        if proj is None:
                            valid = False
                            break
                        un, vn, d_3d = proj
                        if d_3d > 210.0 or not (0.08 <= un <= 0.92 and 0.08 <= vn <= 0.92):
                            valid = False
                            break
                        if not has_unoccluded_los(tm, pos, pt):
                            valid = False
                            break
                    if not valid:
                        break
                    frames_ok.append((pos.tolist(), center.tolist()))
                if valid:
                    return frames_ok, fov_deg

    # Fallback: high overhead orbit right above center (always unoccluded!)
    frames_ok = []
    for fi in range(n_frames):
        az = math.radians(fi * 8.0)
        px = min(max(center[0] + 45.0 * math.cos(az), 5.0), tm.width_m - 5.0)
        py = min(max(center[1] + 45.0 * math.sin(az), 5.0), tm.height_m - 5.0)
        z_dem_cam = float(tm.z_vec(np.array([px]), np.array([py]))[0])
        pz = max(center[2] + 115.0, z_dem_cam + 50.0)
        frames_ok.append(([px, py, pz], center.tolist()))
    return frames_ok, 75.0


def build_camera_path_feasible(tm, waypoints, risk_points):
    pts = np.asarray(waypoints, dtype=np.float64)
    diffs = np.diff(pts[:, :2], axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(ds)])
    tot_s = cum_s[-1]

    frames = []
    fps = 4
    n_drive = 38
    s_drive = np.linspace(0.0, max(0.0, tot_s - 25.0), n_drive)
    for fi, s_val in enumerate(s_drive):
        px = float(np.interp(s_val, cum_s, pts[:, 0]))
        py = float(np.interp(s_val, cum_s, pts[:, 1]))
        pz_road = float(np.interp(s_val, cum_s, pts[:, 2]))
        s_look = min(tot_s, s_val + 28.0)
        tx = float(np.interp(s_look, cum_s, pts[:, 0]))
        ty = float(np.interp(s_look, cum_s, pts[:, 1]))
        tz = float(np.interp(s_look, cum_s, pts[:, 2])) + 1.5
        pos = [round(px, 3), round(py, 3), round(pz_road + 2.6, 3)]
        target = [round(tx, 3), round(ty, 3), round(tz, 3)]
        frames.append({
            "frame_idx": fi,
            "time_s": round(fi / fps, 3),
            "pos": pos,
            "target": target,
            "fov_deg": 60.0,
            "label": "drive",
        })

    for key in ("P_fill", "P_grade", "P_clear"):
        rp = risk_points[key]
        arc, fov = find_inspect_arc(tm, [rp], n_frames=10, fov_deg=58.0)
        for pos, tgt in arc:
            fi = len(frames)
            frames.append({
                "frame_idx": fi,
                "time_s": round(fi / fps, 3),
                "pos": [round(v, 3) for v in pos],
                "target": [round(v, 3) for v in tgt],
                "fov_deg": float(fov),
                "label": "inspect",
            })

    return {"fps": fps, "width": 640, "height": 360, "frames": frames}


def build_camera_path_infeasible(tm, sx, sy, ex, ey, ezs, blocking_ids):
    fps = 4
    frames = []
    # Prioritize blocking exclusion zones; if none, cover all exclusion zones or endpoints
    target_ezs = [ez for ez in ezs if ez["id"] in blocking_ids]
    if not target_ezs:
        target_ezs = list(ezs)

    if target_ezs:
        target_ezs = target_ezs[:5]
        n_per = max(10, 60 // len(target_ezs))
        for ez in target_ezs:
            cx, cy, r = float(ez["cx"]), float(ez["cy"]), float(ez["radius_m"])
            # Sample boundary points around the EZ at z_dem + 3.0 so ALL boundary candidates are visible
            bpts = []
            for k in range(8):
                ang = k * (2.0 * math.pi / 8.0)
                bx = min(max(cx + r * math.cos(ang), 1.0), tm.width_m - 1.0)
                by = min(max(cy + r * math.sin(ang), 1.0), tm.height_m - 1.0)
                bz = float(tm.z_vec(np.array([bx]), np.array([by]))[0]) + 3.0
                bpts.append([bx, by, bz])
            cz = float(tm.z_vec(np.array([cx]), np.array([cy]))[0]) + 3.0
            bpts.append([cx, cy, cz])
            arc, fov = find_inspect_arc(
                tm, bpts, n_frames=n_per, fov_deg=70.0,
                dists=(95.0, 125.0, 150.0, 175.0),
                dzs=(60.0, 85.0, 110.0, 130.0)
            )
            for pos, tgt in arc:
                if len(frames) >= 75:
                    break
                fi = len(frames)
                frames.append({
                    "frame_idx": fi,
                    "time_s": round(fi / fps, 3),
                    "pos": [round(v, 3) for v in pos],
                    "target": [round(v, 3) for v in tgt],
                    "fov_deg": float(fov),
                    "label": "conflict",
                })
    else:
        # No exclusion zones: inspect midpoint and endpoints
        for px, py in [(sx, sy), ((sx + ex) * 0.5, (sy + ey) * 0.5), (ex, ey)]:
            pz = float(tm.z_vec(np.array([px]), np.array([py]))[0]) + 3.0
            arc, fov = find_inspect_arc(tm, [[px, py, pz]], n_frames=20, fov_deg=60.0)
            for pos, tgt in arc:
                fi = len(frames)
                frames.append({
                    "frame_idx": fi,
                    "time_s": round(fi / fps, 3),
                    "pos": [round(v, 3) for v in pos],
                    "target": [round(v, 3) for v in tgt],
                    "fov_deg": float(fov),
                    "label": "conflict",
                })

    return {"fps": fps, "width": 640, "height": 360, "frames": frames}


# ---------------------------------------------------------------------------
# Unified 3D Raymarching & Evidence Renderer (--render, SPEC-14)
# ---------------------------------------------------------------------------

def prepare_render_grids(tm, waypoints, rw, ezs):
    """
    Precomputes road-carved DEM heightfield, distance-to-road mask, and station arc grid
    at DEM resolution so every rendered frame shows 3D cut/fill embankments and pavement.
    """
    z_ren = tm.z_grid.astype(np.float32).copy()
    road_dist = np.full((tm.ny, tm.nx), 1e6, dtype=np.float32)
    road_s = np.zeros((tm.ny, tm.nx), dtype=np.float32)

    if waypoints:
        pts = np.asarray(waypoints, dtype=np.float64)
        diffs = np.diff(pts[:, :2], axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_s = np.concatenate([[0.0], np.cumsum(ds)])
        half_w = rw * 0.5
        pad = half_w + 8.0

        for i in range(len(pts) - 1):
            ax, ay, az = pts[i]
            bx, by, bz = pts[i + 1]
            s_a = cum_s[i]
            s_b = cum_s[i + 1]
            x_min = max(0, int(math.floor((min(ax, bx) - pad) * tm.inv_dx)))
            x_max = min(tm.nx - 1, int(math.ceil((max(ax, bx) + pad) * tm.inv_dx)))
            y_min = max(0, int(math.floor((min(ay, by) - pad) * tm.inv_dy)))
            y_max = min(tm.ny - 1, int(math.ceil((max(ay, by) + pad) * tm.inv_dy)))
            if x_max < x_min or y_max < y_min:
                continue
            xs = tm.x_grid[x_min:x_max + 1][None, :]
            ys = tm.y_grid[y_min:y_max + 1][:, None]
            vx = bx - ax
            vy = by - ay
            l2 = vx * vx + vy * vy
            t = np.clip(((xs - ax) * vx + (ys - ay) * vy) / max(l2, 1e-12), 0.0, 1.0)
            cx = ax + t * vx
            cy = ay + t * vy
            d = np.hypot(xs - cx, ys - cy)
            sub_d = road_dist[y_min:y_max + 1, x_min:x_max + 1]
            upd = d < sub_d
            if np.any(upd):
                sub_d[upd] = d[upd].astype(np.float32)
                zr_seg = (az + t * (bz - az)).astype(np.float32)
                sr_seg = (s_a + t * (s_b - s_a)).astype(np.float32)
                sub_s = road_s[y_min:y_max + 1, x_min:x_max + 1]
                sub_s[upd] = sr_seg[upd]
                sub_z = z_ren[y_min:y_max + 1, x_min:x_max + 1]
                # Blend road deck & cut/fill batter smoothly into terrain
                w_blend = np.clip(1.0 - np.maximum(0.0, d - half_w) / 6.0, 0.0, 1.0).astype(np.float32)
                sub_z[upd] = sub_z[upd] * (1.0 - w_blend[upd]) + zr_seg[upd] * w_blend[upd]

    gy_r, gx_r = np.gradient(z_ren, float(tm.dy), float(tm.dx))
    ez_grid = np.zeros((tm.ny, tm.nx), dtype=np.int8)  # 1 inside, 2 border ring
    if ezs:
        XX, YY = np.meshgrid(tm.x_grid, tm.y_grid)
        for ez in ezs:
            ed = np.hypot(XX - ez["cx"], YY - ez["cy"])
            ez_grid[ed <= ez["radius_m"]] = 1
            ez_grid[np.abs(ed - ez["radius_m"]) <= 2.2] = 2

    return z_ren, gx_r.astype(np.float32), gy_r.astype(np.float32), road_dist, road_s, ez_grid


def render_all_frames(tm, cam_path, waypoints, rw, ezs, risk_points, out_dir, status):
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    z_ren, gx_r, gy_r, road_dist, road_s, ez_grid = prepare_render_grids(tm, waypoints, rw, ezs)

    W_img = int(cam_path["width"])
    H_img = int(cam_path["height"])
    half_w = float(rw) * 0.5
    nx, ny = tm.nx, tm.ny
    inv_dx = float(tm.inv_dx)
    inv_dy = float(tm.inv_dy)
    W_dem = float(tm.width_m)
    H_dem = float(tm.height_m)

    # Precompute ray march steps
    ts = np.array([
        1.5, 3, 5, 7.5, 10.5, 14, 18, 22.5, 28, 34, 41, 49, 58, 68, 79, 92,
        106, 122, 140, 160, 183, 209, 238, 271, 309, 352, 401, 456, 519, 591, 673, 766, 875
    ], dtype=np.float32)

    xs_pix = (np.arange(W_img, dtype=np.float32) + 0.5) / W_img * 2.0 - 1.0
    ys_pix = 1.0 - (np.arange(H_img, dtype=np.float32) + 0.5) / H_img * 2.0
    grid_x, grid_y = np.meshgrid(xs_pix, ys_pix)

    for fr in cam_path["frames"]:
        pos = np.asarray(fr["pos"], dtype=np.float32)
        target = np.asarray(fr["target"], dtype=np.float32)
        fov_deg = float(fr["fov_deg"])

        f = target - pos
        f /= max(float(np.linalg.norm(f)), 1e-6)
        r = np.cross(f, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        rn = float(np.linalg.norm(r))
        r = np.array([1.0, 0.0, 0.0], dtype=np.float32) if rn < 1e-6 else r / rn
        u = np.cross(r, f)

        tan_y = math.tan(math.radians(fov_deg) * 0.5)
        tan_x = tan_y * (W_img / H_img)
        dirs = f[None, None, :] + (grid_x * tan_x)[:, :, None] * r[None, None, :] + (grid_y * tan_y)[:, :, None] * u[None, None, :]
        dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
        dx = dirs[:, :, 0].ravel()
        dy = dirs[:, :, 1].ravel()
        dz = dirs[:, :, 2].ravel()

        # Sky gradient
        sky_t = np.clip((dz + 0.05) / 0.55, 0.0, 1.0)
        img = np.empty((H_img * W_img, 3), dtype=np.float32)
        img[:, 0] = 195.0 * (1.0 - sky_t) + 70.0 * sky_t
        img[:, 1] = 220.0 * (1.0 - sky_t) + 130.0 * sky_t
        img[:, 2] = 242.0 * (1.0 - sky_t) + 210.0 * sky_t
        depth_buf = np.full(H_img * W_img, 1e6, dtype=np.float32)

        mask = dz < 0.45
        idx_m = np.nonzero(mask)[0]
        if len(idx_m) > 0:
            rx = dx[idx_m]
            ry = dy[idx_m]
            rz = dz[idx_m]
            t_hit = np.full(len(idx_m), -1.0, dtype=np.float32)
            t_prev = np.zeros(len(idx_m), dtype=np.float32)
            active = np.ones(len(idx_m), dtype=bool)

            for t_cur in ts:
                act_i = np.nonzero(active)[0]
                if len(act_i) == 0:
                    break
                px_w = pos[0] + rx[act_i] * t_cur
                py_w = pos[1] + ry[act_i] * t_cur
                pz_w = pos[2] + rz[act_i] * t_cur
                in_b = (px_w >= 0.0) & (px_w <= W_dem) & (py_w >= 0.0) & (py_w <= H_dem)
                if not np.any(in_b):
                    t_prev[act_i] = t_cur
                    continue
                ib = act_i[in_b]
                ix = np.clip((px_w[in_b] * inv_dx).astype(np.int32), 0, nx - 1)
                iy = np.clip((py_w[in_b] * inv_dy).astype(np.int32), 0, ny - 1)
                hit = pz_w[in_b] <= z_ren[iy, ix]
                if np.any(hit):
                    ih = ib[hit]
                    t_hit[ih] = t_cur
                    active[ih] = False
                miss = ib[~hit]
                t_prev[miss] = t_cur

            hit_mask = t_hit > 0.0
            if np.any(hit_mask):
                hi = np.nonzero(hit_mask)[0]
                t_lo = t_prev[hi]
                t_hi = t_hit[hi]
                for _ in range(4):
                    t_mid = 0.5 * (t_lo + t_hi)
                    px_m = pos[0] + rx[hi] * t_mid
                    py_m = pos[1] + ry[hi] * t_mid
                    pz_m = pos[2] + rz[hi] * t_mid
                    fx = np.clip(px_m * inv_dx, 0.0, nx - 1.0001)
                    fy = np.clip(py_m * inv_dy, 0.0, ny - 1.0001)
                    ix0 = fx.astype(np.int32)
                    iy0 = fy.astype(np.int32)
                    tx = fx - ix0
                    ty = fy - iy0
                    zt = (
                        (1.0 - tx) * (1.0 - ty) * z_ren[iy0, ix0]
                        + tx * (1.0 - ty) * z_ren[iy0, ix0 + 1]
                        + (1.0 - tx) * ty * z_ren[iy0 + 1, ix0]
                        + tx * ty * z_ren[iy0 + 1, ix0 + 1]
                    )
                    below = pz_m <= zt
                    t_hi = np.where(below, t_mid, t_hi)
                    t_lo = np.where(below, t_lo, t_mid)

                t_fin = 0.5 * (t_lo + t_hi)
                hx = pos[0] + rx[hi] * t_fin
                hy = pos[1] + ry[hi] * t_fin
                hz = pos[2] + rz[hi] * t_fin
                ix = np.clip((hx * inv_dx + 0.5).astype(np.int32), 0, nx - 1)
                iy = np.clip((hy * inv_dy + 0.5).astype(np.int32), 0, ny - 1)

                gx_v = gx_r[iy, ix]
                gy_v = gy_r[iy, ix]
                inv_n = 1.0 / np.sqrt(gx_v * gx_v + gy_v * gy_v + 1.0)
                shade = np.clip((gx_v * 0.55 + gy_v * 0.40 + 0.73) * inv_n, 0.25, 1.0)

                elev_t = np.clip((hz - 1410.0) / 250.0, 0.0, 1.0)
                col = np.empty((len(hi), 3), dtype=np.float32)
                low = elev_t < 0.5
                t1 = elev_t * 2.0
                t2 = (elev_t - 0.5) * 2.0
                col[low, 0] = 68.0 * (1.0 - t1[low]) + 135.0 * t1[low]
                col[low, 1] = 115.0 * (1.0 - t1[low]) + 130.0 * t1[low]
                col[low, 2] = 62.0 * (1.0 - t1[low]) + 118.0 * t1[low]
                col[~low, 0] = 135.0 * (1.0 - t2[~low]) + 215.0 * t2[~low]
                col[~low, 1] = 130.0 * (1.0 - t2[~low]) + 218.0 * t2[~low]
                col[~low, 2] = 118.0 * (1.0 - t2[~low]) + 225.0 * t2[~low]

                cont = np.abs((hz % 10.0) - 5.0) > 4.65
                col[cont] *= 0.86
                col *= shade[:, None]

                # Road surface & cut/fill batter (bilinearly interpolated road_dist for smooth edges)
                fx_h = np.clip(hx * inv_dx, 0.0, nx - 1.0001)
                fy_h = np.clip(hy * inv_dy, 0.0, ny - 1.0001)
                ixh = fx_h.astype(np.int32)
                iyh = fy_h.astype(np.int32)
                txh = fx_h - ixh
                tyh = fy_h - iyh
                rd = (
                    (1.0 - txh) * (1.0 - tyh) * road_dist[iyh, ixh]
                    + txh * (1.0 - tyh) * road_dist[iyh, ixh + 1]
                    + (1.0 - txh) * tyh * road_dist[iyh + 1, ixh]
                    + txh * tyh * road_dist[iyh + 1, ixh + 1]
                )
                rs = road_s[iy, ix]
                batter = (rd > half_w) & (rd <= half_w + 5.5)
                if np.any(batter):
                    col[batter] = np.array([142.0, 128.0, 110.0], dtype=np.float32) * shade[batter, None]
                asphalt = rd <= half_w
                if np.any(asphalt):
                    col[asphalt] = np.array([48.0, 52.0, 58.0], dtype=np.float32)
                    edge_stripe = asphalt & (rd >= half_w - 0.8)
                    col[edge_stripe] = np.array([235.0, 235.0, 235.0], dtype=np.float32)
                    center_dash = asphalt & (rd <= 0.45) & ((rs % 10.0) < 5.0)
                    col[center_dash] = np.array([245.0, 200.0, 50.0], dtype=np.float32)

                # Exclusion zones
                ez_m = ez_grid[iy, ix]
                in_ez = ez_m == 1
                ring_ez = ez_m == 2
                if np.any(in_ez):
                    col[in_ez] = col[in_ez] * 0.55 + np.array([215.0, 45.0, 45.0], dtype=np.float32) * 0.45
                if np.any(ring_ez):
                    col[ring_ez] = np.array([250.0, 65.0, 55.0], dtype=np.float32)

                fog = np.clip((t_fin - 260.0) / 700.0, 0.0, 0.42)[:, None]
                col = col * (1.0 - fog) + np.array([185.0, 205.0, 225.0], dtype=np.float32) * fog

                img[idx_m[hi]] = np.clip(col, 0.0, 255.0)
                depth_buf[idx_m[hi]] = t_fin

        pil_img = Image.fromarray(img.reshape(H_img, W_img, 3).astype(np.uint8))
        draw = ImageDraw.Draw(pil_img)

        # Draw 3D risk markers / EZ beacons if in frustum and unoccluded
        markers = []
        if status == "feasible" and risk_points:
            markers = [
                ("P_fill", risk_points["P_fill"], (255, 140, 0)),
                ("P_grade", risk_points["P_grade"], (0, 220, 255)),
                ("P_clear", risk_points["P_clear"], (255, 50, 180)),
            ]
        elif ezs:
            for ez in ezs:
                cz = float(tm.z_vec(np.array([ez["cx"]]), np.array([ez["cy"]]))[0]) + 3.0
                markers.append((ez["id"], [ez["cx"], ez["cy"], cz], (255, 60, 60)))

        depth_2d = depth_buf.reshape(H_img, W_img)
        for mname, mpt, mcol in markers:
            proj = project_point(pos, target, fov_deg, mpt, W_img, H_img)
            if proj is not None:
                un, vn, d_3d = proj
                if 0.02 <= un <= 0.98 and 0.02 <= vn <= 0.98 and d_3d <= 250.0:
                    px_i = min(max(int(round(un * W_img)), 0), W_img - 1)
                    py_i = min(max(int(round(vn * H_img)), 0), H_img - 1)
                    if d_3d <= depth_2d[py_i, px_i] + 6.0:
                        rad_px = max(4, min(10, int(600.0 / max(d_3d, 20.0))))
                        draw.ellipse(
                            [px_i - rad_px, py_i - rad_px, px_i + rad_px, py_i + rad_px],
                            fill=mcol, outline=(255, 255, 255), width=2
                        )
                        draw.text((px_i + rad_px + 3, py_i - 6), mname, fill=(255, 255, 255))

        # Minimal crisp HUD bar
        draw.rectangle([8, 8, 250, 30], fill=(20, 24, 30))
        draw.text(
            (14, 13),
            f"F{fr['frame_idx']:02d} t={fr['time_s']:.2f}s [{fr['label'].upper()}]",
            fill=(240, 245, 250),
        )

        out_path = os.path.join(frames_dir, f"frame_{fr['frame_idx']:04d}.png")
        pil_img.save(out_path)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def solve_scenario(input_dir, output_dir, render=False):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(input_dir, "scenario.json")) as f:
        sc = json.load(f)
    with open(os.path.join(input_dir, "dem_meta.json")) as f:
        meta = json.load(f)

    tm = TerrainModel(os.path.join(input_dir, "dem.npz"), meta)
    scenario_id = sc["scenario_id"]
    sx, sy = float(sc["start_xy"][0]), float(sc["start_xy"][1])
    ex, ey = float(sc["end_xy"][0]), float(sc["end_xy"][1])
    rw = float(sc.get("road_width_m", 7.0))
    half_w = rw * 0.5
    ezs = sc.get("exclusion_zones", [])
    constraints = sc.get("constraints", {})

    # 1. Fast topological & endpoint feasibility check
    topo_ok, conflict_reason, blocking_ids = check_2d_topology(tm, sx, sy, ex, ey, half_w, ezs)

    solved = None
    if topo_ok:
        # Try both standard Forward and standard Reverse to pick lowest earthwork
        primary_passes = [
            dict(ds=15.0, n_theta=16, dthetas=(-2, -1, 0, 1, 2), cell_xy=18.0, cell_z=6.0,
                 g_max=0.095, max_cf=15.0, w_len=5.0, w_ew=0.35, h_weight=1.35, margin=0.6,
                 max_expansions=70000, reverse=False),
            dict(ds=15.0, n_theta=16, dthetas=(-2, -1, 0, 1, 2), cell_xy=18.0, cell_z=6.0,
                 g_max=0.095, max_cf=15.0, w_len=5.0, w_ew=0.35, h_weight=1.35, margin=0.6,
                 max_expansions=70000, reverse=True),
        ]
        for cfg in primary_passes:
            raw_xy = run_hybrid_astar(tm, sx, sy, ex, ey, half_w, rw, ezs, **cfg)
            if raw_xy is not None:
                res = refine_alignment(tm, raw_xy, sx, sy, ex, ey, rw, ezs, constraints)
                if res is not None:
                    if solved is None or res[1]["earthwork_m3"] < solved[1]["earthwork_m3"]:
                        solved = res

        # Fallback passes for narrow counterfactual corridors / steep barriers
        if solved is None:
            fallback_passes = [
                dict(ds=10.0, n_theta=24, dthetas=(-2, -1, 0, 1, 2), cell_xy=10.0, cell_z=5.0,
                     g_max=0.097, max_cf=17.2, w_len=3.0, w_ew=0.10, h_weight=1.65, margin=0.25,
                     max_expansions=90000, reverse=False),
                dict(ds=10.0, n_theta=24, dthetas=(-2, -1, 0, 1, 2), cell_xy=10.0, cell_z=5.0,
                     g_max=0.097, max_cf=17.2, w_len=3.0, w_ew=0.10, h_weight=1.65, margin=0.25,
                     max_expansions=90000, reverse=True),
                dict(ds=20.0, n_theta=12, dthetas=(-2, -1, 0, 1, 2), cell_xy=22.0, cell_z=8.0,
                     g_max=0.098, max_cf=17.6, w_len=2.0, w_ew=0.02, h_weight=2.0, margin=0.20,
                     max_expansions=80000, reverse=False),
            ]
            for cfg in fallback_passes:
                raw_xy = run_hybrid_astar(tm, sx, sy, ex, ey, half_w, rw, ezs, **cfg)
                if raw_xy is not None:
                    res = refine_alignment(tm, raw_xy, sx, sy, ex, ey, rw, ezs, constraints)
                    if res is not None:
                        solved = res
                        break

        if solved is None:
            conflict_reason = (
                "No kinematic, grade-feasible (<=10%), curvature-feasible (>=15m), "
                "and cut/fill-feasible (<=18m) alignment exists between start and end "
                "around the given exclusion zones."
            )
            blocking_ids = [ez["id"] for ez in ezs]

    if solved is not None:
        waypoints, metrics, risk_points = solved
        report = {
            "scenario_id": scenario_id,
            "status": "feasible",
            "conflict_reason": "",
            "metrics": metrics,
        }
        alignment = {"waypoints": waypoints}
        camera_path = build_camera_path_feasible(tm, waypoints, risk_points)
    else:
        waypoints = []
        risk_points = {}
        report = {
            "scenario_id": scenario_id,
            "status": "infeasible",
            "conflict_reason": conflict_reason,
            "metrics": {},
        }
        alignment = {"waypoints": []}
        camera_path = build_camera_path_infeasible(tm, sx, sy, ex, ey, ezs, blocking_ids)

    with open(os.path.join(output_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(output_dir, "alignment.json"), "w") as f:
        json.dump(alignment, f)
    with open(os.path.join(output_dir, "camera_path.json"), "w") as f:
        json.dump(camera_path, f, indent=2)

    if render:
        render_all_frames(tm, camera_path, waypoints, rw, ezs, risk_points, output_dir, report["status"])


def main():
    parser = argparse.ArgumentParser(description="Alpine Highway Alignment Solver & Visual Evidence Renderer")
    parser.add_argument("--input-dir", required=True, help="Input scenario directory")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--render", action="store_true", help="Render 640x360 RGB PNG frames")
    args = parser.parse_args()
    solve_scenario(args.input_dir, args.output_dir, render=args.render)


if __name__ == "__main__":
    main()
