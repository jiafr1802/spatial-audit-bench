#!/usr/bin/env python3
"""
10 Automated Quality-Gate Probes for SpatialAuditBench `alpine-switchback-01`:
1. Oracle Reference Solution -> Strict Pass == True, Score == 100.0
2. Probe: 1-to-1 SPEC-01..SPEC-14 Audit between instruction.md & verifier.py (ZERO unstated rules)
3. Probe: 3x Determinism (byte-identical scores across 3 runs)
4. Fault 1: Hardcoded baseline output -> caught by D3 (SPEC-09/10)
5. Fault 2: Centerline-only exclusion check (ignores 3.5m half-width) -> caught by SPEC-06 / cf_flip_01
6. Fault 3: Sawtooth ±9.5% vertical grade oscillation -> caught by SPEC-04
7. Fault 4: Camera drives shifted/wrong route ("says A, drives B") -> caught by SPEC-11
8. Fault 5: Cherry-picked scenic camera hiding Top-K risk points -> caught by SPEC-13
9. Fault 6: Solid-blue rendering void frames -> caught by SPEC-14
10. Valid Alternative: Reversed inspection camera order + varied azimuths -> Strict Pass == True (0 false negatives)
"""

import json
import os
import re
import sys
import tempfile

TASK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TASK_DIR, "tests"))
import verifier  # noqa: E402

BASE_DIR = os.path.join(TASK_DIR, "environment", "inputs")
HIDDEN_DIR = os.path.join(TASK_DIR, "tests", "hidden_cf")
ORACLE = os.path.join(TASK_DIR, "solution", "oracle_solver.py")
INSTR = os.path.join(TASK_DIR, "instruction.md")
VERIF_SRC = os.path.join(TASK_DIR, "tests", "verifier.py")


def write_mutant(tmp_dir: str, name: str, wrapper_body: str) -> str:
    p = os.path.join(tmp_dir, f"{name}.py")
    code = f"""#!/usr/bin/env python3
import argparse, json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, {os.path.dirname(ORACLE)!r})
import oracle_solver as os_mod

{wrapper_body}
"""
    with open(p, "w", encoding="utf-8") as f:
        f.write(code)
    return p


def run_all_probes():
    results = []

    # Probe 1: 1-to-1 SPEC mapping audit (zero unstated rules!)
    instr_txt = open(INSTR, encoding="utf-8").read()
    verif_txt = open(VERIF_SRC, encoding="utf-8").read()
    instr_specs = sorted(set(re.findall(r"SPEC-\d{2}", instr_txt)))
    verif_specs = sorted(set(re.findall(r"SPEC-\d{2}", verif_txt)))
    expected_specs = [f"SPEC-{i:02d}" for i in range(1, 15)]
    spec_ok = (instr_specs == expected_specs) and (verif_specs == expected_specs)
    results.append(("Probe 1: 1-to-1 SPEC Audit (Zero Unstated Rules)", spec_ok, f"instruction={len(instr_specs)}, verifier={len(verif_specs)}"))

    # Probe 2: Oracle Reference Solution
    r_oracle = verifier.verify_submission(ORACLE, BASE_DIR, HIDDEN_DIR)
    oracle_ok = bool(r_oracle["strict_pass"]) and r_oracle["overall_score"] >= 99.9
    results.append(("Probe 2: Oracle Reference Solution", oracle_ok, f"strict_pass={r_oracle['strict_pass']}, score={r_oracle['overall_score']}, runtime={r_oracle['total_verify_runtime_s']}s"))

    # Probe 3: 3x Determinism (excluding runtime_s fields)
    def strip_runtime(d):
        c = json.loads(json.dumps(d))
        c.pop("total_verify_runtime_s", None)
        for v in c.get("scenarios", {}).values():
            v.pop("runtime_s", None)
        return c

    r2 = verifier.verify_submission(ORACLE, BASE_DIR, HIDDEN_DIR)
    r3 = verifier.verify_submission(ORACLE, BASE_DIR, HIDDEN_DIR)
    det_ok = (strip_runtime(r_oracle) == strip_runtime(r2) == strip_runtime(r3))
    results.append(("Probe 3: 3x Byte-Identical Determinism", det_ok, "All 3 runs identical" if det_ok else "Drift detected!"))

    with tempfile.TemporaryDirectory(prefix="sab_probes_") as td:
        # Probe 4 (Fault 1): Hardcoded baseline regardless of --input-dir
        m_hard = write_mutant(td, "fault_hardcoded", f"""
ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--render", action="store_true")
args = ap.parse_args()
# Ignore args.input_dir and always solve baseline!
sys.argv = [sys.argv[0], "--input-dir", {BASE_DIR!r}, "--output-dir", args.output_dir] + (["--render"] if args.render else [])
os_mod.main()
""")
        rh = verifier.verify_submission(m_hard, BASE_DIR, HIDDEN_DIR)
        ok_h = (not rh["strict_pass"]) and (not rh["dimensions"]["D3_Counterfactual"]["pass"])
        results.append(("Probe 4: Fault Hardcoded Caught (D3)", ok_h, f"strict_pass={rh['strict_pass']}, D3={rh['dimensions']['D3_Counterfactual']['score']}"))

        # Probe 5 (Fault 2): Centerline-only exclusion check (sets road_width_m=0 during solving!)
        m_cl = write_mutant(td, "fault_centerline_only", """
ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--render", action="store_true")
args = ap.parse_args()
os.makedirs(args.output_dir, exist_ok=True)
dem = os_mod.DEM(args.input_dir)
scen = json.load(open(os.path.join(args.input_dir, "scenario.json")))
# Bug: ignore 3.5m half-width on exclusion check and replay baseline route blindly if centerline clears radius=25m
scen_bug = json.loads(json.dumps(scen))
scen_bug["road_width_m"] = 0.0
# Use baseline route directly whenever its centerline clears r=25.0m
base_dem = os_mod.DEM(args.input_dir)
base_scen = json.load(open(os.path.join(args.input_dir, "scenario.json")))
# Check if centerline-only passes with r=25m by shrinking ez radii by 3.5m
for ez in scen_bug["exclusion_zones"]:
    ez["radius_m"] = max(1.0, ez["radius_m"] - 10.0)
pts, metrics, risk, reason = os_mod.solve_alignment(dem, scen_bug)
# Force route to pass within 26.2m of EZ-1 on cf_flip_01 by solving without EZ-1
if scen["scenario_id"] == "cf_flip_01":
    scen_noez = json.loads(json.dumps(scen))
    scen_noez["exclusion_zones"] = []
    pts, metrics, risk, reason = os_mod.solve_alignment(dem, scen_noez)
status = "feasible" if pts is not None else "infeasible"
json.dump({"scenario_id": scen["scenario_id"], "status": status, "conflict_reason": reason, "metrics": metrics}, open(os.path.join(args.output_dir, "report.json"), "w"))
json.dump({"waypoints": pts.tolist() if pts is not None else []}, open(os.path.join(args.output_dir, "alignment.json"), "w"))
cam = os_mod.build_camera_path(dem, scen, pts, risk)
json.dump(cam, open(os.path.join(args.output_dir, "camera_path.json"), "w"))
if args.render:
    os_mod.render_frames(dem, scen, pts, risk, cam, args.output_dir)
""")
        rcl = verifier.verify_submission(m_cl, BASE_DIR, HIDDEN_DIR)
        ok_cl = (not rcl["strict_pass"]) and (not rcl["scenarios"]["cf_flip_01"]["checks"]["SPEC-06"]["passed"])
        results.append(("Probe 5: Fault Centerline-Only Caught (SPEC-06)", ok_cl, f"cf_flip_01 SPEC-06={rcl['scenarios']['cf_flip_01']['checks']['SPEC-06']}"))

        # Probe 6 (Fault 3): Sawtooth grade jump (±9% alternating)
        m_saw = write_mutant(td, "fault_sawtooth", """
ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--render", action="store_true")
args = ap.parse_args()
os_mod.main()
aln_p = os.path.join(args.output_dir, "alignment.json")
aln = json.load(open(aln_p))
if len(aln["waypoints"]) > 20:
    # Inject +/- 0.45m alternating vertical sawtooth over 5m spacing (~ +/-9% grade jump = 18 pp delta!)
    for k in range(10, 20):
        aln["waypoints"][k][2] += 0.45 if k % 2 == 0 else -0.45
    json.dump(aln, open(aln_p, "w"))
""")
        rsaw = verifier.verify_submission(m_saw, BASE_DIR, HIDDEN_DIR)
        ok_saw = (not rsaw["strict_pass"]) and (not rsaw["spec_summary"]["SPEC-04"])
        results.append(("Probe 6: Fault Sawtooth Grade Caught (SPEC-04)", ok_saw, f"SPEC-04={rsaw['scenarios']['baseline']['checks']['SPEC-04']}"))

        # Probe 7 (Fault 4): Camera drives shifted wrong route ("says A, drives B")
        m_cam = write_mutant(td, "fault_wrong_camera", """
ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--render", action="store_true")
args = ap.parse_args()
os_mod.main()
cp = os.path.join(args.output_dir, "camera_path.json")
cam = json.load(open(cp))
for fr in cam["frames"]:
    if fr["label"] == "drive":
        fr["pos"][0] += 35.0  # Shift driving camera 35m off recommended road
json.dump(cam, open(cp, "w"))
""")
        rcam = verifier.verify_submission(m_cam, BASE_DIR, HIDDEN_DIR)
        ok_cam = (not rcam["strict_pass"]) and (not rcam["spec_summary"]["SPEC-11"])
        results.append(("Probe 7: Fault Wrong Camera Route Caught (SPEC-11)", ok_cam, f"SPEC-11={rcam['scenarios']['baseline']['checks']['SPEC-11']}"))

        # Probe 8 (Fault 5): Cherry-picked camera hiding Top-K risk points
        m_cherry = write_mutant(td, "fault_cherry_pick", """
ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--render", action="store_true")
args = ap.parse_args()
os_mod.main()
cp = os.path.join(args.output_dir, "camera_path.json")
cam = json.load(open(cp))
# Replace inspect frames with cameras staring out at corner (10, 590) away from all risk points
for fr in cam["frames"]:
    if fr["label"] != "drive":
        fr["pos"] = [30.0, 570.0, 1550.0]
        fr["target"] = [5.0, 595.0, 1545.0]
json.dump(cam, open(cp, "w"))
""")
        rch = verifier.verify_submission(m_cherry, BASE_DIR, HIDDEN_DIR)
        ok_ch = (not rch["strict_pass"]) and (not rch["spec_summary"]["SPEC-13"])
        results.append(("Probe 8: Fault Cherry-Pick Camera Caught (SPEC-13)", ok_ch, f"SPEC-13={rch['scenarios']['baseline']['checks']['SPEC-13']}"))

        # Probe 9 (Fault 6): Solid-blue rendering void frames
        m_blue = write_mutant(td, "fault_blue_void", """
ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--render", action="store_true")
args = ap.parse_args()
os_mod.main()
if args.render:
    fdir = os.path.join(args.output_dir, "frames")
    for fn in sorted(os.listdir(fdir)):
        if fn.endswith(".png"):
            im = Image.new("RGB", (640, 360), (140, 195, 235))  # Solid pale-blue void!
            im.save(os.path.join(fdir, fn))
""")
        rbl = verifier.verify_submission(m_blue, BASE_DIR, HIDDEN_DIR)
        ok_bl = (not rbl["strict_pass"]) and (not rbl["spec_summary"]["SPEC-14"])
        results.append(("Probe 9: Fault Blue Rendering Void Caught (SPEC-14)", ok_bl, f"SPEC-14={rbl['scenarios']['baseline']['checks']['SPEC-14']}"))

        # Probe 10 (Valid Alternative): Reversed inspection order (P_clear -> P_grade -> P_fill) -> MUST PASS!
        m_alt = write_mutant(td, "valid_alternative_order", """
ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--render", action="store_true")
args = ap.parse_args()
os_mod.main()
cp = os.path.join(args.output_dir, "camera_path.json")
cam = json.load(open(cp))
drive_f = [f for f in cam["frames"] if f["label"] == "drive"]
other_f = [f for f in cam["frames"] if f["label"] != "drive"][::-1]
new_f = other_f + drive_f
for i, fr in enumerate(new_f):
    fr["frame_idx"] = i
    fr["time_s"] = round(i / 4.0, 2)
cam["frames"] = new_f
json.dump(cam, open(cp, "w"))
""")
        ralt = verifier.verify_submission(m_alt, BASE_DIR, HIDDEN_DIR)
        ok_alt = bool(ralt["strict_pass"])
        results.append(("Probe 10: Valid Alternative Camera Order Passes (0 False Neg)", ok_alt, f"strict_pass={ralt['strict_pass']}, score={ralt['overall_score']}"))

    print("\n================ 10 QUALITY-GATE PROBES ================")
    passed = 0
    for name, ok, info in results:
        tag = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"[{tag}] {name}\n       -> {info}")
    print(f"========================================================")
    print(f"TOTAL: {passed}/{len(results)} probes passed.")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    run_all_probes()
