# Method notes

All sizes are physical. The constants live in `pipeline_v1/ctmap/flaptrace_common.py`.

| Quantity | Value | Note |
|---|---|---|
| Smoothing, contrast phases | sigma 0.5 mm | keeps thin vessels |
| Smoothing, noncontrast phase | sigma 0.8 mm | lowers baseline noise |
| Hessian scales | sigma 0.5, 0.7, 1.1 mm | derivatives per mm, sigma-squared normalised |
| Vessel score W | (T - median) / robust SD of T in muscle, 0 where EA <= 0 | vessel: W > 3; weak: W < 2 |
| Path cost | 0.03 + 1 / (1 + exp((W - 3) / 0.75)) | per mm of path |
| Longest gap | grade A <= 3.2 mm, grade B <= 5.0 mm | true 3D length of consecutive steps that touch a weak voxel |
| Fascial band | 1.4 mm under the deep fascia, W > 3, EA >= 15 HU | exits are local minima of path cost within 5.5 mm, then moved to the strongest W within 2.5 mm |

**Gap thresholds.** On a 0.67 x 0.67 x 0.80 mm grid one full diagonal step is 1.24 mm. One weak voxel touches two steps, up to 2.48 mm. Two weak voxels touch three steps, up to 3.72 mm. Grade A at 3.2 mm (about 2.5 diagonal steps) accepts one weak voxel in any direction, and two unless the path is fully diagonal. Grade B at 5.0 mm is four diagonal steps, up to three weak voxels.

**Grades, fibula.** A: vessel fraction >= 0.85, gap <= 3.2 mm, terminal EA >= 40 HU, rises at least 1.5 mm towards the fascia. B: >= 0.70, <= 5.0 mm, >= 15 HU. C: >= 0.60, <= 12 mm.

**Grades, ALT and DIEP.** A: >= 0.90, <= 3.2 mm, terminal and mean EA >= 60 HU, A-V >= 20 HU, visible subcutaneous continuation, and an arterial or mixed phase pattern. B: >= 0.80, <= 5.0 mm, terminal EA >= 30 HU, mean EA >= 40 HU, subcutaneous continuation. C: >= 0.70, <= 8 mm, mean EA >= 25 HU, flap pedicle only. A-V is EA - max(0, EL), so a negative delayed value never raises it. Indeterminate and venous paths stop at grade B and are flagged `manual_check`.

**Anatomical limits.** ALT: skin offset -45 to +90 mm from the ASIS-patella line, subfascial path 8 to 95 mm. DIEP: junction at least 30 mm along the DIEA from its iliac origin, path 12 to 95 mm, exit within 95 mm of the midline. All can be changed in the case file.

**Coordinate frame.** `pipeline_v1` registers both contrast phases to the noncontrast phase and saves `cta_reg.npy` and `late_reg.npy`; every later stage, including the axial slice sheets, reads those files. `pipeline_v2_soft_tissue` keeps the arterial phase as the reference and moves the other two.

**What the phantom does not test.** It has uniform muscle, no intermuscular fat, five perforators, correlated Gaussian noise and rigid motion. Real scans give more grade B and C candidates.
