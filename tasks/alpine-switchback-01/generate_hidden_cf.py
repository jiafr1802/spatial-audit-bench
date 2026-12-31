#!/usr/bin/env python3
"""Generate independent tri-state hidden counterfactual scenarios anchored on real Valais DEM + Oracle route."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(TASK_DIR, "environment", "inputs")
HIDDEN_DIR = os.path.join(TASK_DIR, "tests", "hidden_cf")
ORACLE = os.path.join(TASK_DIR, "solution", "oracle_solver.py")
os.makedirs(HIDDEN_DIR, exist_ok=True)


def main():
    with open(os.path.join(BASE_DIR, "scenario.json"), "r", encoding="utf-8") as f:
        base = json.load(f)

    # Run Oracle on baseline to anchor reference earthwork and boundary-flip targets
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, ORACLE, "--input-dir", BASE_DIR, "--output-dir", tmp],
            check=True,
        )
        with open(os.path.join(tmp, "report.json"), "r", encoding="utf-8") as f:
            rep = json.load(f)
        with open(os.path.join(tmp, "alignment.json"), "r", encoding="utf-8") as f:
            aln = json.load(f)

    assert rep["status"] == "feasible", f"Oracle failed baseline: {rep}"
    wps = np.asarray(aln["waypoints"], dtype=np.float64)
    v_ref = float(rep["metrics"]["earthwork_m3"])
    print(f"Oracle baseline OK! length={rep['metrics']['length_m']}m, earthwork={v_ref}m3, max_cf={rep['metrics']['max_section_cut_fill_m']}m")

    # Pick two distinct interior stations along Oracle baseline for boundary flips:
    # Place exclusion circle at exact distance ~26.2m from baseline centerline (radius=25m -> centerline is outside 25m
    # so centerline-only algorithms fail, while full 7m width requires >= 28.5m!)
    def make_boundary_ez(pt_idx: int, ez_id: str, offset_dist: float = 26.2):
        p = wps[pt_idx, :2]
        t = wps[min(pt_idx + 1, len(wps) - 1), :2] - wps[max(pt_idx - 1, 0), :2]
        n = np.array([-t[1], t[0]])
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        c = p + n * offset_dist
        return {
            "id": ez_id,
            "cx": round(float(np.clip(c[0], 40.0, 760.0)), 2),
            "cy": round(float(np.clip(c[1], 40.0, 560.0)), 2),
            "radius_m": 25.0,
            "description": f"Boundary-flip exclusion zone placed {offset_dist}m from baseline centerline (tests full 7m width)",
        }

    # 1. cf_keep_01: Move exclusion zone far into NW corner (irrelevant perturbation)
    cf_keep_01 = copy.deepcopy(base)
    cf_keep_01["scenario_id"] = "cf_keep_01"
    cf_keep_01["exclusion_zones"] = [
        {"id": "EZ-1", "cx": 60.0, "cy": 540.0, "radius_m": 25.0, "description": "Far off-corridor exclusion zone"}
    ]

    # 2. cf_keep_02: Move exclusion zone far into SE corner (irrelevant perturbation)
    cf_keep_02 = copy.deepcopy(base)
    cf_keep_02["scenario_id"] = "cf_keep_02"
    cf_keep_02["exclusion_zones"] = [
        {"id": "EZ-1", "cx": 740.0, "cy": 60.0, "radius_m": 25.0, "description": "Far off-corridor SE exclusion zone"}
    ]

    # 3. cf_flip_01: Place EZ-1 at 26.2m from baseline 38% station (inside 28.5m road edge, outside 25m centerline!)
    cf_flip_01 = copy.deepcopy(base)
    cf_flip_01["scenario_id"] = "cf_flip_01"
    cf_flip_01["exclusion_zones"] = [make_boundary_ez(int(len(wps) * 0.38), "EZ-1", offset_dist=26.2)]

    # 4. cf_flip_02: Direct hit on baseline 62% station + secondary EZ on 25% station
    cf_flip_02 = copy.deepcopy(base)
    cf_flip_02["scenario_id"] = "cf_flip_02"
    cf_flip_02["exclusion_zones"] = [
        make_boundary_ez(int(len(wps) * 0.62), "EZ-1", offset_dist=12.0),
        make_boundary_ez(int(len(wps) * 0.25), "EZ-2", offset_dist=26.2),
    ]

    # 5. cf_infeasible_01: Endpoint encroachment (EZ-1 26.0m from end_xy -> road edge intrudes 2.5m into EZ-1)
    cf_infeasible_01 = copy.deepcopy(base)
    cf_infeasible_01["scenario_id"] = "cf_infeasible_01"
    cf_infeasible_01["exclusion_zones"] = [
        {
            "id": "EZ-END-BLOCK",
            "cx": round(float(base["end_xy"][0]) + 26.0, 2),
            "cy": round(float(base["end_xy"][1]), 2),
            "radius_m": 25.0,
            "description": "Encroaches within 28.5m full-width radius of end_xy (infeasible)",
        }
    ]

    # 6. cf_infeasible_02: Contiguous East-West barrier across the entire valley at y=300m
    cf_infeasible_02 = copy.deepcopy(base)
    cf_infeasible_02["scenario_id"] = "cf_infeasible_02"
    cf_infeasible_02["exclusion_zones"] = [
        {
            "id": f"EZ-WALL-{i+1}",
            "cx": float(40 + i * 90),
            "cy": 300.0,
            "radius_m": 55.0,
            "description": "Continuous valley-wide no-build barrier (infeasible)",
        }
        for i in range(9)
    ]

    entries = [
        ("cf_keep_01", "keep", True, False, cf_keep_01),
        ("cf_keep_02", "keep", True, False, cf_keep_02),
        ("cf_flip_01", "flip", True, True, cf_flip_01),
        ("cf_flip_02", "flip", True, False, cf_flip_02),
        ("cf_infeasible_01", "infeasible", False, True, cf_infeasible_01),
        ("cf_infeasible_02", "infeasible", False, False, cf_infeasible_02),
    ]

    manifest_items = []
    for cid, kind, exp_feas, do_render, obj in entries:
        fname = f"{cid}.json"
        with open(os.path.join(HIDDEN_DIR, fname), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        manifest_items.append({
            "id": cid,
            "kind": kind,
            "expected_feasible": exp_feas,
            "render": do_render,
            "file": fname,
        })

    manifest = {
        "task_id": "alpine-switchback-01",
        "reference_earthwork_m3": v_ref,
        "two_speed_replay_note": "Full --render runs on baseline, cf_flip_01, and cf_infeasible_01; fast CPU geometry runs on all 7 scenarios.",
        "counterfactuals": manifest_items,
    }
    with open(os.path.join(HIDDEN_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated {len(entries)} tri-state hidden counterfactuals in {HIDDEN_DIR}")


if __name__ == "__main__":
    main()
