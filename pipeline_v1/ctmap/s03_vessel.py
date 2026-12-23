"""Stage 3: multiscale 3D Hessian tubularity on the registered arterial phase, then the normalised vessel score W.

W = (T - median of T in muscle) / robust SD of T in muscle, kept only where arterial enhancement is positive. Later stages
call a voxel vessel when W > 3 and weak when W < 2. Scales are 0.5, 0.7 and 1.1 mm at any voxel size."""
import numpy as np
from flaptrace_common import jload, jdump, Grid, tubularity, score, HESSIAN_MM


def run(cfg, out):
    g = jload(f'{out}/geometry.json'); G = Grid(g['px'], g['cta']['dz'])
    T = tubularity(np.load(f'{out}/cta_reg.npy').astype(np.float32), np.load(f'{out}/bone.npy'), G)
    W, med, sd, t = score(T, np.load(f'{out}/EA.npy'), np.load(f'{out}/mus.npy')); np.save(f'{out}/W.npy', W)
    log = dict(scales_mm=list(HESSIAN_MM), T_muscle_median=med, T_muscle_robust_sd=sd, T_muscle_pct=[float(x) for x in np.percentile(t, [50, 90, 99, 99.9])], W_vox_gt3=int((W > 3).sum()))
    jdump(log, f'{out}/s03_log.json', indent=1); return log
