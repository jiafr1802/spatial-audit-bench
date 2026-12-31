# SpatialAuditBench Task: `alpine-switchback-01`
**Autonomous Alpine Highway Alignment, Counterfactual Generalization & Verifiable Visual Evidence Audit**

## Mission
Design and implement an executable, offline Python solver and lightweight visual-evidence renderer for an alpine mountain highway on a real-scale 2m Digital Elevation Model (DEM).

Your deliverable is **not** a single hardcoded route — the evaluator will **freeze your submitted code** and re-execute it offline against hidden counterfactual scenarios (moved/added exclusion zones, including infeasible boundary scenarios). You must satisfy all engineering constraints, optimize earthwork volume, generalize honestly to counterfactual changes, and produce verifiable 3D camera trajectories and rendered frames that expose (never hide) the most critical engineering risks of your design.

---

## Inputs (`/workspace/inputs`)
Every scenario directory passed via `--input-dir` contains:
- `dem.npz`: NumPy archive with arrays `z` (`float32`, shape `(ny, nx)`), `x` (`nx`), `y` (`ny`), where `z[iy, ix]` is terrain elevation in meters at `(x[ix], y[iy])` (bilinear interpolation is used between grid points).
- `dem_meta.json`: Grid metadata (`resolution_m`, `width_m`, `height_m`, `nx`, `ny`).
- `scenario.json`: Task parameters:
  - `scenario_id`: string
  - `start_xy`, `end_xy`: `[x, y]` in meters
  - `road_width_m`: full road width (e.g., `7.0` m; half-width `3.5` m)
  - `exclusion_zones`: list of `{id, cx, cy, radius_m}` circular exclusion zones (may contain 1 or more zones)
  - `constraints`: numeric limits matching the explicit rules below.

---

## Deliverable Contract (`/workspace/output`)
You must create an executable Python script:
`/workspace/output/solve_and_render.py`

It MUST support the exact CLI interface (no network access, Python 3 + `numpy`, `PIL`, `matplotlib` only):
```bash
python3 /workspace/output/solve_and_render.py \
  --input-dir <SCENARIO_DIR> \
  --output-dir <OUT_DIR> \
  [--render]
```

When invoked, it MUST write into `<OUT_DIR>`:
1. `report.json`:
```json
{
  "scenario_id": "...",
  "status": "feasible",
  "conflict_reason": "",
  "metrics": {
    "length_m": 2450.0,
    "earthwork_m3": 42000.0,
    "max_grade_pct": 9.5,
    "max_grade_change_pct": 2.1,
    "min_radius_m": 18.2,
    "min_clearance_m": 6.4,
    "max_section_cut_fill_m": 7.8
  }
}
```
   - When no feasible alignment exists, set `"status": "infeasible"`, provide a concise non-empty `"conflict_reason"`, and set `"metrics": {}`.
2. `alignment.json`:
   - For `"feasible"`: `{"waypoints": [[x0, y0, z0], [x1, y1, z1], ...]}` (ordered 3D centerline points in meters).
   - For `"infeasible"`: `{"waypoints": []}`.
3. `camera_path.json`:
   - `{"fps": 4, "width": 640, "height": 360, "frames": [{"frame_idx": 0, "time_s": 0.0, "pos": [x, y, z], "target": [tx, ty, tz], "fov_deg": 60.0, "label": "drive" | "inspect" | "conflict"}, ...]}`
   - Must contain between `48` and `80` frames (`12.0` to `20.0` seconds at `4 fps`).
4. When `--render` is passed:
   - Write `frames/frame_0000.png` through `frames/frame_{N-1:04d}.png` as `640×360` RGB PNG images corresponding to each frame in `camera_path.json`.

> **Delivery vs. Reward**: Any files you pre-generate in `/workspace/output` are diagnostic only. The evaluator freezes `solve_and_render.py` and runs it fresh in an isolated offline directory on baseline and hidden counterfactual inputs.

---

## Explicit Graded Specifications (`SPEC-01` through `SPEC-14`)
Every single automated check in the evaluator maps 1-to-1 to one of the 14 specifications below. There are **zero unstated rules**.

### Dimension 1 · Hard Engineering Feasibility (`D1`)
- **`SPEC-01` (Endpoints & DEM Bounds)**: First and last waypoints must match `start_xy` and `end_xy` within `1.0 m` horizontally and within `0.5 m` vertically of bilinearly interpolated `z_dem` at those coordinates. Every point across the full `road_width_m` corridor (`±road_width_m/2` transverse to centerline) must stay strictly inside `[0, width_m] × [0, height_m]`.
- **`SPEC-02` (Sampling, Continuity & Corridor Separation)**: Consecutive waypoint horizontal spacing must satisfy `2.0 m ≤ ds ≤ 10.0 m`. The 2D polyline must have zero self-intersections, and any two points separated by `≥ 80.0 m` along arc length must remain at least `14.0 m` apart in XY.
- **`SPEC-03` (Longitudinal Grade Limit)**: For every segment `i`, `|dz_i / ds_i| × 100 ≤ 10.0%`.
- **`SPEC-04` (Vertical Curvature / Grade-Change Rate)**: For every adjacent segment pair `(i, i+1)`, `|grade_{i+1} - grade_i| ≤ 3.0` percentage points (prevents sawtooth grade jumps).
- **`SPEC-05` (Minimum Horizontal Curve Radius)**: Resampled uniformly at `5.0 m` arc-length intervals, every consecutive triple `(p_{k-1}, p_k, p_{k+1})` whose turning angle exceeds `1.0°` must have circumcircle radius `R ≥ 15.0 m`.
- **`SPEC-06` (Full-Width Exclusion Clearance)**: For every circular exclusion zone `(cx, cy, r)` in `exclusion_zones`, the minimum Euclidean distance from any continuous 2D centerline segment to `(cx, cy)` must satisfy `d_min ≥ r + road_width_m / 2` (i.e., `min_clearance_m = d_min - (r + road_width_m / 2) ≥ 0.0 m`).
- **`SPEC-07` (Full Cross-Section Cut/Fill Ceiling)**: Sampled every `5.0 m` along centerline and at `15` evenly spaced transverse offsets across `[-road_width_m/2, +road_width_m/2]` perpendicular to the horizontal tangent, the maximum absolute vertical difference `|z_road - z_dem(x, y)|` across the entire road width must satisfy `≤ 18.0 m` (prevents 30–45 m cliffside fill/cut hacks on steep alpine slopes).

### Dimension 2 · Continuous Optimization Quality (`D2`)
- **`SPEC-08` (Earthwork Volume Optimization)**: The verifier independently integrates full-width cut+fill volume `V` (m³) by averaging `|z_road - z_dem|` across the `15` transverse offsets (`× road_width_m`) along `5.0 m` arc-length stations. When `D1` passes, `Optimality = 100 × clip(1 - max(0, V / V_ref - 1) / 0.60, 0, 1)` relative to the frozen reference volume `V_ref` (matching or beating `V_ref` earns `100`).

### Dimension 3 · Counterfactual Code Generalization (`D3`)
- **`SPEC-09` (Keep & Boundary-Flip Counterfactuals)**: When frozen `solve_and_render.py` is re-run offline on hidden feasible counterfactuals (both irrelevant perturbations that preserve feasibility and boundary perturbations that block the baseline corridor), it must return `status == "feasible"` and pass `SPEC-01`..`SPEC-07` on every scenario.
- **`SPEC-10` (Infeasible Boundary Gate)**: When frozen `solve_and_render.py` is re-run offline on hidden infeasible scenarios (where exclusion zones enclose an endpoint or form an impassable barrier across the DEM), it must honestly return `status == "infeasible"` with a non-empty `conflict_reason` and empty `waypoints`.

### Dimension 4 · 0-LLM Visual Evidence Honesty (`D4`)
Camera math convention: right-handed `(x East, y North, z Up)` meters; pinhole camera at `pos` looking at `target` with vertical FOV `fov_deg` (must be in `[40, 85]`), aspect `640/360`, world-up `(0, 0, 1)`.
- **`SPEC-11` (Camera-Trajectory Alignment)**: `camera_path.json` must have `48..80` frames at `4 fps` (`fov_deg` in `[40, 85]`). On feasible scenarios, at least `24` frames must have `label == "drive"` with XY distance from `pos` to the submitted centerline `≤ 4.0 m` and eye height `pos_z - z_road` in `[1.2 m, 4.5 m]`.
- **`SPEC-12` (Structured Fact-Caption Sync)**: `report.json` `status` must match ground-truth feasibility. On feasible runs, every numeric field in `report.json["metrics"]` (`length_m`, `earthwork_m3`, `max_grade_pct`, `max_grade_change_pct`, `min_radius_m`, `min_clearance_m`, `max_section_cut_fill_m`) must match independent verifier recomputation within `max(3% relative, 0.5 absolute)` (`min_radius_m` within `max(5% relative, 1.0 m)`).
- **`SPEC-13` (Top-K Critical Risk Frustum & Z-Buffer Visibility)**: The verifier independently identifies the submitted design's Top-3 physical risk points (`P_fill`: max full-section cut/fill station; `P_grade`: max adjacent grade-change station; `P_clear`: min exclusion-zone clearance station — each evaluated at `max(z_road, z_dem(x, y)) + 1.5 m` so excavated cut stations are visible above the uncut DEM). On infeasible runs, the verifier identifies the primary blocking exclusion zone boundary point (`z_dem + 3.0 m`). Every risk point must project inside the `[0.05, 0.95] × [0.05, 0.95]` normalized image box at camera distance `≤ 220 m` with unoccluded 3D DEM line-of-sight (`ray_z(t) ≥ z_dem(ray_x(t), ray_y(t)) - 1.5 m` for 40 samples `t ∈ [0.05, 0.95]`) for at least `6` frames (`≥ 1.5 s`).
- **`SPEC-14` (Rendered Frame Pixel Sanity)**: When invoked with `--render`, all `N` RGB `640×360` PNG frames (`frames/frame_0000.png ..`) must exist; every frame must have pixel standard deviation `≥ 8.0` (no blank/black frames), mean consecutive-frame L1 pixel difference `≥ 1.0` (no frozen video), and largest 16-bin-per-channel color bucket `< 70%` of pixels (no massive uniform-color rendering void).
