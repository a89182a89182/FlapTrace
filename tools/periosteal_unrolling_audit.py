"""Bone-surface-anchored radial unrolling audit for periosteal vessels.

    python tools/periosteal_unrolling_audit.py --run OUTDIR          (a finished pipeline_v1 output folder)

A dilated bone mask hides vessels that run on the periosteum. This check finds the outer 400 HU cortical surface separately
on the arterial and delayed phases, unrolls the tissue 0.4 to 30 mm outside it, and only then subtracts, so a small shift of
the bone between phases leaves no bright rim. Writes PREFIX_Ds.npy (slice x angle x depth, HU) and PREFIX_centres.json.
SPDX-License-Identifier: GPL-3.0-only
"""
import argparse, json, numpy as np, scipy.ndimage as ndi

def unroll_volume(a_path, v_path, fib_path, out_prefix, px, k0=0, ka=0, kb=None):
    A = np.load(a_path, mmap_mode="r")
    V = np.load(v_path, mmap_mode="r")
    fib = np.load(fib_path, mmap_mode="r")
    kb = kb or min(len(fib), k0 + len(A)); nt = 360
    th = np.deg2rad(np.arange(nt))
    dr = 0.1
    rr = np.arange(0, 22, dr)
    ro = np.arange(0.4, 30.01, 0.2)

    def unroll_slice(img, fm):
        lab, _ = ndi.label((img > 400) & ndi.binary_dilation(fm, iterations=3))
        if lab.max() == 0:
            return np.zeros((nt, len(ro)), np.float32), np.zeros(nt), (0.0, 0.0)
        L = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        m = ndi.binary_fill_holes(lab == L)
        cy, cx = ndi.center_of_mass(m)
        ys = cy + np.outer(np.sin(th), rr) / px
        xs = cx + np.outer(np.cos(th), rr) / px
        inm = ndi.map_coordinates(m.astype(np.float32), [ys, xs], order=1) > 0.5
        p = ndi.map_coordinates(img, [ys, xs], order=1)
        last = np.array([np.nonzero(r)[0].max() if r.any() else 0 for r in inm])
        rs = np.empty(nt)
        for t in range(nt):
            j = last[t]
            while j < len(rr) - 1 and p[t, j] >= 400:
                j += 1
            rs[t] = rr[j - 1] + dr * (p[t, j - 1] - 400) / max(p[t, j - 1] - p[t, j], 1e-3) if j > 0 else 0.0
        R = rs[:, None] + ro[None, :]
        u = ndi.map_coordinates(img, [cy + np.sin(th)[:, None] * R / px, cx + np.cos(th)[:, None] * R / px],
                                order=1, mode="constant", cval=-1000)
        return u.astype(np.float32), rs, (float(cy), float(cx))

    UA = np.zeros((kb - ka, nt, len(ro)), np.float32)
    UV = np.zeros_like(UA)
    centres = []
    for k in range(ka, kb):
        ua, rsa, c = unroll_slice(np.asarray(A[k - k0], np.float32), np.asarray(fib[k]))
        uv, _, _ = unroll_slice(np.asarray(V[k - k0], np.float32), np.asarray(fib[k]))
        UA[k - ka] = ua
        UV[k - ka] = uv
        centres.append([k, c[0], c[1], float(rsa.mean())])

    D = UA - UV
    np.save(out_prefix + "_Ds.npy", ndi.gaussian_filter(D, (0.8, 1.0, 0.8)))
    with open(out_prefix + "_centres.json", "w", encoding="utf-8") as fh:
        json.dump(centres, fh)
    has = np.abs(D).sum((1, 2)) > 0; D = D[has]
    print(f"{has.sum()} slices with fibula. Mean |A-V| at 0.4-0.8 mm from cortex: {np.abs(D[:, :, :3]).mean():.1f} HU vs muscle (3-6 mm): {np.abs(D[:, :, 13:28]).mean():.1f} HU")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="pipeline_v1 output folder: uses cta_reg.npy, late_reg.npy, fib.npy and geometry.json")
    ap.add_argument("--arterial"); ap.add_argument("--venous"); ap.add_argument("--fibula"); ap.add_argument("--px", type=float)
    ap.add_argument("--out-prefix", default="periosteal_unroll"); ap.add_argument("--k0", type=int, default=0, help="first slice of the phase volumes, on the fibula mask grid")
    ap.add_argument("--ka", type=int, default=0); ap.add_argument("--kb", type=int); a = ap.parse_args()
    if a.run:
        with open(f"{a.run}/geometry.json", encoding="utf-8") as fh: a.px = json.load(fh)["px"]
        a.arterial, a.venous, a.fibula = (f"{a.run}/{n}.npy" for n in ("cta_reg", "late_reg", "fib"))
    if not (a.arterial and a.venous and a.fibula and a.px): ap.error("give --run, or --arterial, --venous, --fibula and --px")
    unroll_volume(a.arterial, a.venous, a.fibula, a.out_prefix, a.px, a.k0, a.ka, a.kb)
