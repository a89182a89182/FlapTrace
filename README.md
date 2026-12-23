# FlapTrace

**CT angiographic perforator mapping for free flap planning. Offline, deterministic, open source.**

FlapTrace turns a triphasic CT angiogram (noncontrast, arterial, delayed) into

- a single-file 3D planner page that opens offline in any desktop browser, with the axial CTA slices behind every traced perforator,
- a ruler map of fascial exits on the unrolled skin, and
- a CSV table with position, source vessel, path length and continuity grade.

It covers the fibula osteocutaneous flap (`pipeline_v1`) and the anterolateral thigh (ALT) and deep inferior epigastric perforator (DIEP) flaps (`pipeline_v2_soft_tissue`). It uses conventional image processing only: no trained model, no language model, no network access at run time.

> **Research prototype. Not a medical device and not for clinical decisions.** See [DISCLAIMER.md](DISCLAIMER.md).

## Quick start with the synthetic phantom (no patient data)

Python 3.10 or newer, 8 GB RAM, no GPU.

```bash
python -m venv flaptrace_env
source flaptrace_env/bin/activate          # Windows: flaptrace_env\Scripts\activate
pip install -r requirements.txt
python tools/run_phantom_demo.py
```

The command generates a mathematical calf CTA as DICOM, runs the full pipeline twice, checks that both tables are byte-identical, and prints the localisation error against the known truth. One pipeline run took about 20 seconds on our 24-thread Windows desktop. Then open `phantom_demo/run1/fibula_planner.html`.

To look before installing anything, open `examples/phantom_fibula_planner.html` in a browser.

## Your own scan

Work on de-identified DICOM on a local machine.

**Fibula**

```bash
python tools/build_manifest.py DICOM_DIR manifest.json --pre 1 --cta 2 --late 3 --range 100 700
python pipeline_v1/ctmap/run_all.py examples/example_fibula_case.json out/fibula
```

The series numbers and slice range above, and all scan-specific values in the `examples/example_*_case.json` templates for the fibula, ALT and DIEP, are invented placeholders. Replace them with values from your own scan.

The case file needs the slice range and crop box around one calf, the side, and one seed on each of five vessels (ATA, PTA, peroneal, GSV, SSV) read off a single mid-calf slice. `docs/WORKFLOW.md` goes through it step by step.

**ALT and DIEP**

```bash
python pipeline_v2_soft_tissue/soft_tissue_pipeline.py examples/example_alt_case.json out/alt
python pipeline_v2_soft_tissue/soft_tissue_pipeline.py examples/example_diep_case.json out/diep
```

The case file needs the DICOM folder, series numbers and slice range. Landmarks and pedicles are found automatically, which requires both sides of the pelvis in the field of view (32 to 36 cm).

**Slice order.** Everywhere in FlapTrace, slice 0 is the most cranial slice. In `pipeline_v1`, `seed_slice_k` counts from the first slice of `slice_index_range`.

**Different grids.** If the noncontrast or delayed series is thicker, coarser or has another field of view, it is resampled onto the arterial grid along DICOM coordinates.

## Contents

| Path | What it is |
|---|---|
| `pipeline_v1/ctmap/` | Fibula pipeline, nine stages (`run_all.py`, `s01` to `s09`), and `flaptrace_common.py`, the thresholds and filters shared by both pipelines |
| `pipeline_v2_soft_tissue/` | ALT and DIEP pipeline |
| `tools/run_phantom_demo.py` | Phantom, two runs, hash check, accuracy, in one command |
| `tools/generate_synthetic_phantom.py` | Synthetic triphasic calf DICOM generator |
| `tools/evaluate_phantom.py` | Compares a result with the phantom's known perforators |
| `tools/synthetic_vessel_sensitivity.py` | How thin a vessel the pipeline still traces |
| `tools/build_manifest.py` | DICOM folder to slice manifest |
| `tools/periosteal_unrolling_audit.py` | Check of the periosteal zone hidden by bone masks |
| `examples/` | Case file templates, and planner page and ruler map of the phantom |
| `docs/` | Workflow, method notes |

## Licence and citation

Copyright (C) 2026 Yung-Hsu Lei and Hsiang-Shun Shih. GNU General Public License, version 3 only (`GPL-3.0-only`), see [LICENSE](LICENSE). Three.js is included under the MIT licence, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you use FlapTrace, please cite the accompanying tutorial: *Building a Computed Tomography Angiography Perforator Mapping Tool for Free Flap Surgery With AI Coding Agents: Tutorial for Clinicians*.
