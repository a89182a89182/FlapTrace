# Workflow, fibula flap

1. **Scan.** Triphasic lower-extremity CTA: noncontrast, arterial, delayed. Slices of 1 mm or thinner for the arterial phase.
2. **De-identify** on a local, offline machine. Keep the spatial tags, `RescaleSlope`, `RescaleIntercept` and `SeriesNumber`.
3. **Index.** `python tools/build_manifest.py DICOM_DIR manifest.json --pre 1 --cta 2 --late 3 --range I0 I1`. The tool prints slice count, z range, spacing and pixel size of each series. `I0` and `I1` are the first and last slice of the calf, with 0 the most cranial slice, from about 9 cm above the fibular head to 3 cm below the lateral malleolus.
4. **Case file.** Copy `examples/example_fibula_case.json` and set
   - `slice_index_range`: the same `I0`, `I1`;
   - `crop_yx`: first row, last row, first column, last column of a box around one calf, on the arterial series;
   - `side`;
   - `seed_slice_k`: one mid-calf slice on which tibia, fibula and all five vessels are clearly separate, counted from `I0`;
   - `trunk_seeds`: `[row, column]` of each vessel on that slice, **measured from the corner of the crop box**. The seed snaps to the brightest enhancement within 2 mm.

   Figure 4C of the tutorial shows the five seeds on an axial slice.
5. **Run.** `python pipeline_v1/ctmap/run_all.py CASE.json OUTDIR`
6. **Check the logs before the pictures.** `s02_log.json`: residual shift should be 0.3 voxel or less. `s04_log.json`: every trunk should run through most of the calf. `s05_log.json`: `KH` and `KL` are the fibular head and malleolus slices; compare the length with the CT.
7. **Review.** Open `fibula_planner.html`. For every candidate of interest, move through its axial slices from origin to fascia.
8. **Confirm.** Mark the two ruler distances on the skin and look for the vessel with a handheld 8 to 10 MHz Doppler. Direct exploration decides. High-frequency ultrasound may be added where available.

## When something goes wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| `no slices of series ... in slice_index_range` | Range or series number does not match the manifest | Rerun `build_manifest.py` and read the printed table |
| `ATA and PTA never separate` | Two seeds fell on the same vessel | Pick the seeds again on a slice where the vessels are apart |
| `only one bone found on the seed slice` | Crop box cuts off the fibula, or the slice is too proximal | Widen `crop_yx` or change `seed_slice_k` |
| `series ... covers z ... but the arterial range needs ...` | Noncontrast scan is shorter than the CTA | Reduce `slice_index_range` |
| `patella not found` (ALT) | Slice range ends above the knee | Extend `k_range` distally |
| Bright double contours in the subtraction | Patient moved between phases | Check `s02_log.json`; exclude the region if the residual stays large |
| Hundreds of candidates | Noisy scan or veins filled in the arterial phase | Start from grades A and B; read `EA` against `EL` |
