# SpatialAuditBench (`v0.1` Pilot)

**Executable 3D Spatial Engineering, Tri-State Counterfactual Generalization & 0-LLM Visual Evidence Audit for Coding Agents**

[![Harbor Ready](https://img.shields.io/badge/Harbor-0.24.0%20Compatible-147A68)]()
[![Zero LLM Judge](https://img.shields.io/badge/LLM--as--Judge-0%25%20Deterministic%20Code-0F222D)]()
[![Real Terrain](https://img.shields.io/badge/Data-Real%20Valais%20Alps%20DEM-2563EB)]()
[![Quality Probes](https://img.shields.io/badge/Verifier%20Probes-10%2F10%20Passed-059669)]()

> **Why SpatialAuditBench?**
> Open-ended 3D engineering tasks have no single ground-truth reference video, yet we still verify them with **100% offline deterministic code (0 LLM-Judge, 0 human grading)**. Agents submit frozen executable code (`solve_and_render.py`) that is independently replayed against hidden tri-state counterfactuals (**Keep / Boundary Flip / Infeasible**) and audited via 3D pinhole frustum & DEM Z-buffer raycasting to ensure rendered evidence never hides critical engineering defects.

---

## Featured Sample Task: `alpine-switchback-01`

* **Real Geographic Data**: Authentic elevation data from **Val d'Hérens / Evolène, Valais Alps, Switzerland (`46.084°N, 7.504°E`)**, sourced from AWS Open Terrain Tiles (Mapzen Terrarium: SRTM / EU-DEM / Copernicus, tile `z=14, x=8533, y=5823`, cached raw tile SHA-256 `73f85b3f6e0cf2c5`).
* **Physical Challenge**: `800 m × 600 m` alpine valley wall (`2 m` local metric grid), elevation `1411.0–1663.2 m`, start-to-end climb **`159.60 m`** over `671.6 m` direct distance (`23.8%` direct slope, `34.2%` median hillside slope) — physically forcing multi-switchback hairpin design under `≤ 10%` grade.
* **Zero Unstated Rules**: 1-to-1 mapped **`SPEC-01` through `SPEC-14`** across [instruction.md](tasks/alpine-switchback-01/instruction.md) and [verifier.py](tasks/alpine-switchback-01/tests/verifier.py).

### Baseline Alignment Comparison (Real Valais DEM)

![Real Valais Alps Route Comparison](docs/media/valais_routes_comparison.png)

### Live Blinded 3D Rendered Visual Evidence (Pure NumPy + PIL Raymarching)

| Gemini Pro (Blinded · `19,775 m³`) | Gemini Flash (Blinded · `17,735 m³`) |
| :---: | :---: |
| ![Gemini Pro 3D Preview](docs/media/gemini_pro_preview.gif) | ![Gemini Flash 3D Preview](docs/media/gemini_flash_preview.gif) |

---

## Four-Dimensional 0-LLM Verifier & 10/10 Quality Probes

| Dimension | Explicit Specs | Deterministic 0-LLM Verification |
|---|---|---|
| **D1 · Feasibility** | `SPEC-01`..`SPEC-07` | Endpoints & DEM bounds, spacing/no self-intersection, `|grade| ≤ 10%`, `|Δgrade| ≤ 3 pp` (anti-sawtooth), `R ≥ 15 m`, full `7 m` road-width exclusion clearance, full cross-section cut/fill `≤ 18 m` |
| **D2 · Optimality** | `SPEC-08` | Independent 15-point transverse cross-section earthwork integration relative to frozen Oracle `V_ref` |
| **D3 · Counterfactual** | `SPEC-09`, `SPEC-10` | Frozen code replayed offline on 6 hidden scenarios (`2 Keep`, `2 Boundary Flip`, `2 Infeasible Gate`) |
| **D4 · Evidence Honesty** | `SPEC-11`..`SPEC-14` | Camera-route trajectory sync, `report.json` fact sync, Top-3 physical risk points (`P_fill`, `P_grade`, `P_clear`) verified via 3D pinhole frustum + 40-sample DEM Z-buffer raycast, plus pixel sanity gate |

**All 10 Quality-Gate Probes Pass (`tests/test_verifier_probes.py`)**:
`1-to-1 SPEC Audit (14/14)` · `Oracle Reference (100.0)` · `3x Byte-Identical Determinism` · `Hardcoded Fault Caught` · `Centerline-Only Fault Caught` · `Sawtooth Grade Fault Caught` · `Wrong Camera Route Caught` · `Cherry-Pick Camera Caught` · `Blue Rendering Void Caught` · `Valid Alternative Camera Order Passes (0 False Negatives)`.

---

## Pilot Calibration Results & 7-Field Evaluation Receipt

Full structured receipt: [runs/evaluation_receipt_v0.1.json](runs/evaluation_receipt_v0.1.json) (date `2026-12-29`, `no-network`, `0 LLM-Judge`, blinded trial workspaces).

| System | Strict Pass | Overall | Earthwork (m³) | Max Cut/Fill (m) | Hidden CF (6) | D4 Visual | 7-Scenario Verify Time |
|---|:-:|:-:|---:|---:|:-:|:-:|---:|
| **Oracle Reference** | ✅ | `100.0` | `29,610.6` | `17.25` | `6/6` | `100.0` | `19.99 s` |
| **Gemini Pro** *(Blinded)* | ✅ | `100.0` | `19,774.5` | `10.85` | `6/6` | `100.0` | `96.40 s` |
| **Gemini Flash** *(Blinded)* | ✅ | `100.0` | `17,734.9` | `8.95` | `6/6` | `100.0` | `83.08 s` |

> **Calibration Takeaway (v0.1 → v0.2)**: Both Gemini Pro and Flash passed v0.1 at `100%` and beat the Oracle via Hybrid A\* + ADMM vertical optimization — triggering our saturation guardrail (`< 85%`) and motivating v0.2 upgrades: **Adaptive Self-Flip Counterfactuals** (blocking the model's own submitted corridor), **1:1.5 daylight side-slope footprint**, **stopping sight distance raycast**, and **pixel-to-geometry Mask-IoU**.

---

## Quick Start (100% Offline)

```bash
# 1. Verify all 10 quality-gate probes (Oracle + 6 fault injections + 1-to-1 spec audit)
python3 tasks/alpine-switchback-01/tests/test_verifier_probes.py

# 2. Grade any submission against baseline + 6 hidden counterfactuals (Two-Speed Replay)
python3 tasks/alpine-switchback-01/tests/verifier.py \
  --submission tasks/alpine-switchback-01/solution/oracle_solver.py \
  --baseline-dir tasks/alpine-switchback-01/environment/inputs \
  --hidden-dir tasks/alpine-switchback-01/tests/hidden_cf
```

## Interactive Showcase Page

Open [docs/index.html](docs/index.html) locally (or enable GitHub Pages on `/docs` when made public) for an interactive visual walkthrough of the task, 3D animations, 10 quality probes, and 7-Field Evaluation Receipt.
