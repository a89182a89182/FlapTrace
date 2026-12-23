"""How thin a vessel can FlapTrace still trace? In-silico benchmark that runs the real pipeline code.

    python tools/synthetic_vessel_sensitivity.py --out sensitivity.json                       # synthetic muscle, two scan grids
    python tools/synthetic_vessel_sensitivity.py --real pipeline_v1/out/CASE --out real.json  # muscle of a processed local scan

Each trial puts one gently curved 30 mm vessel of known diameter, blurred by the assumed scanner point spread, into the
arterial phase of a muscle block with CT noise. The block then goes through the functions the pipeline itself uses:
enhancement() for CTA minus Pre, tubularity() and score() for W, path_cost() and minimum-cost tracing for the path, and
path_gap() with the grade thresholds. Diameter 0 is a control: the same block and the same end points, but no vessel.

Traced-length recovery: share of the true centreline that has a path voxel within 1.0 mm with W above the threshold.
SPDX-License-Identifier: GPL-3.0-only
"""
import argparse, json, os, sys
import numpy as np, scipy.ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'pipeline_v1', 'ctmap')]
from flaptrace_common import __version__, Grid, enhancement, tubularity, score, path_cost, path_gap, jload, GAP_A_MM, GAP_B_MM
from generate_synthetic_phantom import add_tube, correlated_noise, NOISE_CORR_MM, HU, BLOOD, FWHM_XY, FWHM_Z

DIAMETERS = (0.0, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2)
ENH = BLOOD['cta']['artery'] - BLOOD['pre']['artery']                    # luminal enhancement, HU
LENGTH, BOX = 30.0, 44.0                                                # vessel length and block edge, mm


def trajectory(rng, ds=0.1):
    """Curved 30 mm centreline around the origin: random direction, 1 mm bow. Columns x, y, z in mm."""
    v = rng.standard_normal(3); v /= np.linalg.norm(v); a = np.cross(v, [1, 0, 0] if abs(v[0]) < 0.9 else [0, 1, 0]); a /= np.linalg.norm(a)
    t = np.linspace(-0.5, 0.5, int(LENGTH / ds) + 1)[:, None]; return v * t * LENGTH + a * np.cos(np.pi * t) * 1.0


def trial(pre, cta, G, pts, d, norm=None):
    """One block through the pipeline functions. pts: centreline in block mm (x, y, z from voxel 0)."""
    n, ny, nx = pre.shape; ax = (np.arange(nx) * G.px, np.arange(ny) * G.px, np.arange(n) * G.dz, G.px, G.dz)
    if d > 0: occ = np.zeros_like(cta); add_tube(occ, pts, d, ax); cta = cta + ENH * np.minimum(occ, 1)
    EA = enhancement(cta, pre, G); none = np.zeros(pre.shape, bool); T = tubularity(cta, none, G)
    W = score(T, EA, ~none)[0] if norm is None else np.where(EA > 0, (T - norm[0]) / norm[1], 0).astype(np.float32)
    vox = lambda p: tuple(int(round(c / s)) for c, s in zip(p[::-1], G.sp))
    m = MCP_Geometric(path_cost(W), sampling=G.sp, fully_connected=True); m.find_costs([vox(pts[0])], [vox(pts[-1])]); path = np.array(m.traceback(vox(pts[-1])))
    w = W[tuple(path.T)]; pm = path * np.array(G.sp); true = pts[:, ::-1]; seg, gap = path_gap(path, w, G.sp); r = {}
    for thr in (3.0, 2.5):
        on = pm[w > thr]; r[f'W{thr:g}'] = float((cKDTree(on).query(true)[0] <= 1.0).mean()) if len(on) else 0.0
    follows = float((cKDTree(pm).query(true)[0] <= 1.0).mean()) >= 0.8; frac = float((w > 3).mean()); end = float(EA[tuple(path[-8:].T)].mean())
    r.update(follows=follows, A=bool(follows and frac >= 0.85 and gap <= GAP_A_MM and end >= 40), AB=bool(follows and frac >= 0.7 and gap <= GAP_B_MM and end >= 15),
             EA=float(EA[tuple(np.rint(true[::5] / np.array(G.sp)).astype(int).T)].mean())); return r


def summarise(R):
    out = {}
    for d, L in R.items():
        o = dict(n=len(L))
        for k in ('W3', 'W2.5'): v = 100 * np.array([r[k] for r in L]); o[f'recovery_{k}_pct'] = dict(mean=round(float(v.mean()), 1), sd=round(float(v.std(ddof=1)), 1), q1=round(float(np.percentile(v, 25)), 1), median=round(float(np.median(v)), 1), q3=round(float(np.percentile(v, 75)), 1))
        o.update(mean_EA_HU=round(float(np.mean([r['EA'] for r in L])), 1), grade_A_pct=round(100 * float(np.mean([r['A'] for r in L])), 1), grade_A_or_B_pct=round(100 * float(np.mean([r['AB'] for r in L])), 1)); out[f'{d:g}'] = o
    return out


def noise_stats(pairs, G):
    c = tuple(slice(6, -6) for _ in range(3))
    return dict(raw_noise_sd_HU=round(float(np.mean([p[1][c].std() for p in pairs])), 1), EA_noise_sd_HU=round(float(np.mean([enhancement(p[1], p[0], G)[c].std() for p in pairs])), 1))


def run_synthetic(px, dz, noise, n, seed):
    G = Grid(px, dz); shape = (int(BOX / dz), int(BOX / px), int(BOX / px)); blur = [m / v for m, v in zip(NOISE_CORR_MM, G.sp)]; mid = np.array([(s - 1) * v / 2 for s, v in zip(shape[::-1], (px, px, dz))])

    def block(i):
        rng = np.random.default_rng([seed, i]); return HU['muscle'] + correlated_noise(shape, noise, rng, blur), HU['muscle'] + 3 + correlated_noise(shape, noise, rng, blur), trajectory(rng) + mid
    B = [block(i) for i in range(n)]
    with ThreadPoolExecutor(4) as ex: R = {d: list(ex.map(lambda b: trial(b[0], b[1], G, b[2], d), B)) for d in DIAMETERS}
    return dict(background='synthetic muscle', pixel_mm=px, slice_mm=dz, assumed_noise_sd_HU=noise, **noise_stats(B, G), results=summarise(R))


def run_real(folder, n, seed):
    """Vessels are placed only where the scan shows plain muscle: inside the muscle mask, 3 mm clear of anything with EA > 60 HU."""
    g = jload(f'{folder}/geometry.json'); G = Grid(g['px'], g['cta']['dz']); lg = jload(f'{folder}/s03_log.json'); norm = (lg['T_muscle_median'], lg['T_muscle_robust_sd'])
    pre, cta, EA, mus, bone = (np.load(f'{folder}/{f}.npy', mmap_mode='r') for f in ('pre', 'cta_reg', 'EA', 'mus', 'bone'))
    free = np.asarray(mus) & (ndi.distance_transform_edt(~((np.asarray(EA) > 60) | np.asarray(bone)), sampling=G.sp) > 3); cand = np.argwhere(free[::4, ::4, ::4]) * 4
    rng = np.random.default_rng([seed, 999]); half = np.array([int(BOX / 2 / s) for s in G.sp]); B = []; tries = 0
    while len(B) < n and tries < 200000:
        tries += 1; c = cand[rng.integers(len(cand))]; t = trajectory(rng); v = np.rint(t[:, ::-1] / np.array(G.sp)).astype(int) + c
        if ((v < 2) | (v >= np.array(free.shape) - 2)).any() or free[tuple(v.T)].mean() < 0.98: continue
        lo = np.maximum(c - half, 0); hi = np.minimum(c + half + 1, free.shape); s = tuple(slice(a, b) for a, b in zip(lo, hi))
        B.append((np.asarray(pre[s], np.float32), np.asarray(cta[s], np.float32), t + ((c - lo) * np.array(G.sp))[::-1]))
    if len(B) < n: raise SystemExit(f'only {len(B)} vessel-free trajectories found')
    with ThreadPoolExecutor(4) as ex: R = {d: list(ex.map(lambda b: trial(b[0], b[1], G, b[2], d, norm), B)) for d in DIAMETERS}
    m = np.asarray(mus); f = free; return dict(background='muscle of a processed scan', pixel_mm=round(G.px, 3), slice_mm=round(G.dz, 3), raw_noise_sd_HU=round(float(np.asarray(cta)[f].std()), 1), EA_noise_sd_HU=round(float(np.asarray(EA)[f].std()), 1), results=summarise(R))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--out', default='sensitivity.json'); ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--real', metavar='DIR', help='pipeline_v1 output folder of a local scan')
    ap.add_argument('--grids', nargs='+', default=['0.67,0.8,12', '0.391,0.625,21'], help='pixel,slice,noiseSD triples'); a = ap.parse_args()
    runs = [run_real(a.real, a.n, a.seed)] if a.real else [run_synthetic(*map(float, g.split(',')), a.n, a.seed) for g in a.grids]
    res = dict(flaptrace=__version__, luminal_enhancement_HU=ENH, psf_fwhm_xy_z_mm=[FWHM_XY, FWHM_Z], trajectories_per_diameter=a.n, vessel_length_mm=LENGTH, runs=runs)
    with open(a.out, 'w', encoding='utf-8') as fh: json.dump(res, fh, indent=1)
    for r in runs:
        print(f"{r['background']}, {r['pixel_mm']} x {r['slice_mm']} mm, raw noise SD {r['raw_noise_sd_HU']} HU, EA noise SD {r['EA_noise_sd_HU']} HU")
        for d, o in r['results'].items(): print(f"  {d:>4} mm  n={o['n']}  W>3 {o['recovery_W3_pct']['mean']:5.1f} ({o['recovery_W3_pct']['sd']:.1f}) %   W>2.5 {o['recovery_W2.5_pct']['mean']:5.1f} ({o['recovery_W2.5_pct']['sd']:.1f}) %   EA {o['mean_EA_HU']:5.1f}   grade A {o['grade_A_pct']:.0f} %   A or B {o['grade_A_or_B_pct']:.0f} %")


if __name__ == '__main__': main()
