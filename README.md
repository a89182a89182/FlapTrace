# FlapTrace

**CT angiographic perforator mapping for free flap planning. Offline, deterministic, open source.**

FlapTrace turns a CT angiogram (noncontrast and arterial phase, and a delayed phase where available) into

- a single-file 3D planner page that opens offline in any desktop browser, with the axial CTA slices behind every traced perforator,
- a ruler map of fascial exits on the unrolled skin, and
- a CSV table with position, source vessel, path length and continuity grade.

It covers the fibula osteocutaneous flap (`automatic` and `pipeline_v1`) and the anterolateral thigh (ALT) and deep inferior epigastric perforator (DIEP) flaps (`pipeline_v2_soft_tissue`). It uses conventional image processing only: no trained model, no language model, no network access at run time.

> **Research prototype. Not a medical device and not for clinical decisions.** See [DISCLAIMER.md](DISCLAIMER.md).

## Automatic version for the fibula flap (Windows, nothing to install)

1. Download `FlapTrace-1.1.0-Windows.zip` from the [Releases](https://github.com/a89182a89182/FlapTrace/releases) page and unpack it. Keep the whole `FlapTrace` folder together; it can be copied to any 64-bit Windows computer. Python and an internet connection are not needed.
2. Open `FlapTrace.exe` and choose the folder or disc that holds the CT images (DICOM files). You can also drop the folder on `FlapTrace.exe`.
3. Wait until the result page opens by itself. Results are saved in `FlapTrace_results` in your user folder.

The scan needs a noncontrast and an arterial series with a slice spacing of 2.1 mm or less, from the knee to the ankle. A delayed series is optional. The program finds the scan phases, the legs, the calf and the 3 main arteries by fixed rules. It stops with a message when a series is missing, the images are too noisy, or it cannot identify the arteries. Always check the labelled slice on the result page: if an artery is labelled wrongly, do not use the result for that leg. 32 GB of memory is recommended for scans with very small pixels.

**Try it with the artificial leg.** `FlapTrace-artificial-leg-DICOM.zip` on the Releases page holds the CT images of an artificial leg (made by `tools/generate_synthetic_phantom.py`, no patient data). `FlapTrace_demo_artificial_leg.mp4` shows the whole process with it. **The ranked list is empty for this leg, and this is expected.** The program ranks only vessels in the part of the fibula that can be taken, and it always keeps 6 cm of bone at each end. The artificial fibula is only about 15 cm long, so just 3 cm in the middle is left. The vessels that were found are in the 3D view and in the table of all candidates.

From source, with the Python packages below installed: `python automatic/app.py` opens the window, and `python automatic/run_auto.py DICOM_DIR OUTDIR` runs without it.

## Quick start from source with the artificial leg (no patient data)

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

**Fibula, with manually marked vessels**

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
| `automatic/` | Automatic fibula version: window (`app.py`), command line (`run_auto.py`), scan phases and legs (`auto_setup.py`), vessels (`auto_vessels.py`) |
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

## Versions

- **1.1.0** (December 2026): automatic fibula version. The planner page shows every CT slice along every candidate. The rules and limits that find, trace and grade the vessels are those of 1.0.0, so result pages still show 1.0.0 as the version of the core. The table of the artificial leg is unchanged (`examples/EXPECTED_SHA256.txt`).
- **1.0.0** (December 2026): first locked version, with manually marked vessels.

## Licence and citation

Copyright (C) 2026 Yung-Hsu Lei and Hsiang-Shun Shih. GNU General Public License, version 3 only (`GPL-3.0-only`), see [LICENSE](LICENSE). Three.js is included under the MIT licence, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you use FlapTrace, please cite the accompanying tutorial: *Building Clinical Software With AI Without Knowing How to Code: Tutorial for Clinicians Using Perforator Mapping on Computed Tomography Angiography as a Worked Example*.
