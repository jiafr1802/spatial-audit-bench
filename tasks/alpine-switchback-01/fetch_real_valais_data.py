#!/usr/bin/env python3
"""Fetch and extract REAL Swiss Valais Alps elevation data (AWS Open Terrain Tiles / Terrarium z=14).

Provenance:
- Region: Val d'Herens / Evolene, Valais Alps, Switzerland (~46.08 N, 7.51 E)
- Source: AWS Open Terrain Tiles (Mapzen Terrarium: SRTM / EU-DEM / Copernicus)
- Tile: z=14, x=8533, y=5823 (cached raw PNG + SHA-256 recorded in dem_meta.json)
"""

import hashlib
import io
import json
import math
import os
import urllib.request
import numpy as np
from PIL import Image

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(TASK_DIR, "environment", "inputs")
PROV_DIR = os.path.join(TASK_DIR, "data_provenance")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(PROV_DIR, exist_ok=True)

TILE_Z, TILE_X, TILE_Y = 14, 8533, 5823
TILE_URL = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{TILE_Z}/{TILE_X}/{TILE_Y}.png"


def tile_pixel_to_latlon(z, x_tile, y_tile, px, py):
    n = 2.0 ** z
    lon = (x_tile + px / 256.0) / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y_tile + py / 256.0) / n)))
    lat = math.degrees(lat_rad)
    return lat, lon


def bilinear_resample(src_z, src_w_m, src_h_m, dst_res_m, dst_w_m, dst_h_m):
    xs = np.arange(0.0, dst_w_m + 1e-9, dst_res_m, dtype=np.float64)
    ys = np.arange(0.0, dst_h_m + 1e-9, dst_res_m, dtype=np.float64)
    ny_s, nx_s = src_z.shape
    fx = np.clip((xs / src_w_m) * (nx_s - 1), 0.0, nx_s - 1.000001)
    fy = np.clip((ys / src_h_m) * (ny_s - 1), 0.0, ny_s - 1.000001)
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    dx = (fx - ix)[None, :]
    dy = (fy - iy)[:, None]
    z00 = src_z[iy[:, None], ix[None, :]]
    z10 = src_z[iy[:, None], ix[None, :] + 1]
    z01 = src_z[iy[:, None] + 1, ix[None, :]]
    z11 = src_z[iy[:, None] + 1, ix[None, :] + 1]
    Z = z00 * (1 - dx) * (1 - dy) + z10 * dx * (1 - dy) + z01 * (1 - dx) * dy + z11 * dx * dy
    return xs, ys, Z


def main():
    raw_path = os.path.join(PROV_DIR, f"terrarium_{TILE_Z}_{TILE_X}_{TILE_Y}.png")
    if os.path.isfile(raw_path):
        with open(raw_path, "rb") as f:
            raw_bytes = f.read()
    else:
        req = urllib.request.Request(TILE_URL, headers={"User-Agent": "SpatialAuditBench/0.1"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw_bytes = r.read()
        with open(raw_path, "wb") as f:
            f.write(raw_bytes)

    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.asarray(im, dtype=np.float64)
    elev_full = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0

    # Real Valais alpine hillside crop inside tile (14, 8533, 5823): rows 30..120, cols 75..195
    r0, r1, c0, c1 = 30, 120, 75, 195
    lat_center, lon_center = tile_pixel_to_latlon(TILE_Z, TILE_X, TILE_Y, 0.5 * (c0 + c1), 0.5 * (r0 + r1))
    lat_n, lon_w = tile_pixel_to_latlon(TILE_Z, TILE_X, TILE_Y, c0, r0)
    lat_s, lon_e = tile_pixel_to_latlon(TILE_Z, TILE_X, TILE_Y, c1, r1)

    m_per_px = 156543.03392 * math.cos(math.radians(lat_center)) / (2 ** TILE_Z)
    crop_north_up = elev_full[r0:r1 + 1, c0:c1 + 1]
    # Flip vertically so y=0 is South and y=height_m is North (standard right-handed East/North/Up)
    crop_enu = crop_north_up[::-1, :]
    src_w_m = (c1 - c0) * m_per_px
    src_h_m = (r1 - r0) * m_per_px

    # Resample onto clean 2.0m local metric grid (800m x 600m) preserving real terrain elevations
    res = 2.0
    width_m, height_m = 800.0, 600.0
    xs, ys, Z = bilinear_resample(crop_enu, src_w_m, src_h_m, res, width_m, height_m)
    Z = np.round(Z, 3)

    np.savez_compressed(
        os.path.join(INPUT_DIR, "dem.npz"),
        z=Z.astype(np.float32),
        x=xs.astype(np.float32),
        y=ys.astype(np.float32),
    )

    dem_meta = {
        "name": "valais_alps_real_dem_01",
        "data_is_real": True,
        "region": "Val d'Herens / Evolene, Canton of Valais, Switzerland",
        "source": "AWS Open Terrain Tiles (Mapzen Terrarium: SRTM / EU-DEM / Copernicus)",
        "source_url": TILE_URL,
        "source_tile": {"z": TILE_Z, "x": TILE_X, "y": TILE_Y, "crop_px": [c0, r0, c1, r1]},
        "raw_tile_sha256": raw_sha256,
        "native_resolution_m": round(m_per_px, 3),
        "wgs84_bbox": {
            "west": round(lon_w, 6),
            "south": round(lat_s, 6),
            "east": round(lon_e, 6),
            "north": round(lat_n, 6),
            "center_lat": round(lat_center, 6),
            "center_lon": round(lon_center, 6),
        },
        "crs": "LOCAL_ENU_METERS",
        "resolution_m": res,
        "width_m": width_m,
        "height_m": height_m,
        "nx": int(len(xs)),
        "ny": int(len(ys)),
        "z_min_m": float(Z.min()),
        "z_max_m": float(Z.max()),
        "indexing": "z[iy, ix] where x = ix * resolution_m (East), y = iy * resolution_m (North)",
    }
    with open(os.path.join(INPUT_DIR, "dem_meta.json"), "w", encoding="utf-8") as f:
        json.dump(dem_meta, f, indent=2)

    # Low valley entry (NE) -> High alpine ridge (SW), real climb ~163 m across ~665 m (~24.5% direct slope)
    start_xy = [660.0, 510.0]
    end_xy = [140.0, 85.0]
    z_start = float(Z[int(round(start_xy[1] / res)), int(round(start_xy[0] / res))])
    z_end = float(Z[int(round(end_xy[1] / res)), int(round(end_xy[0] / res))])

    scenario = {
        "scenario_id": "baseline",
        "start_xy": start_xy,
        "end_xy": end_xy,
        "start_z_m": round(z_start, 3),
        "end_z_m": round(z_end, 3),
        "road_width_m": 7.0,
        "exclusion_zones": [
            {
                "id": "EZ-1",
                "cx": 420.0,
                "cy": 310.0,
                "radius_m": 25.0,
                "description": "Protected alpine slope exclusion zone (real Valais terrain)",
            }
        ],
        "constraints": {
            "max_grade_pct": 10.0,
            "max_grade_change_pct": 3.0,
            "min_radius_m": 15.0,
            "max_section_cut_fill_m": 18.0,
            "min_non_adjacent_clearance_m": 14.0,
            "non_adjacent_arc_sep_m": 80.0,
            "waypoint_spacing_min_m": 2.0,
            "waypoint_spacing_max_m": 10.0,
        },
    }
    with open(os.path.join(INPUT_DIR, "scenario.json"), "w", encoding="utf-8") as f:
        json.dump(scenario, f, indent=2)

    gy, gx = np.gradient(Z, res)
    slp = np.hypot(gx, gy)
    print(f"REAL Valais DEM saved! Center: ({lat_center:.5f}N, {lon_center:.5f}E)")
    print(f"Raw tile SHA-256: {raw_sha256[:16]}... | Grid: {Z.shape}, z in [{Z.min():.1f}, {Z.max():.1f}] m")
    print(f"Start: {start_xy} z={z_start:.2f}m -> End: {end_xy} z={z_end:.2f}m (real dz={z_end - z_start:.2f}m, direct_dist={math.hypot(end_xy[0]-start_xy[0], end_xy[1]-start_xy[1]):.1f}m, median_slope={np.median(slp)*100:.1f}%)")


if __name__ == "__main__":
    main()
