"""Core image-processing stages shared by the ALT and DIEP soft-tissue flap mappers.

Same physics as pipeline_v1: triphasic CTA (noncontrast / arterial / delayed), 3D phase cross-correlation alignment of the
noncontrast and delayed phases onto the arterial phase, subtraction EA = CTA - Pre and EL = Late - Pre, multiscale Hessian
tubularity normalised to muscle (vessel score W), and minimum-cost path tracing. No trained model; every step is
deterministic. Filter scales, thresholds and resampling live in pipeline_v1/ctmap/flaptrace_common.py.

Coordinates: k is the head-to-foot slice index of the arterial series (k = 0 is the most cranial slice); y, x are rows, columns.
SPDX-License-Identifier: GPL-3.0-only
"""
import os, sys, numpy as np, scipy.ndimage as ndi, pydicom
from concurrent.futures import ThreadPoolExecutor
from skimage.registration import phase_cross_correlation
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline_v1', 'ctmap')))
from flaptrace_common import (__version__, jload, jdump, Grid, largest, enhancement, tubularity, score, path_cost, path_gap, fascial_exits,
                              resample_to_grid, same_grid, SIG_BONE_MM, SIG_FASCIA_MM, HESSIAN_MM, GAP_A_MM, GAP_B_MM, W_VESSEL, BAND_MM, EXIT_EA_MIN)

NTHREADS = min(16, os.cpu_count() or 4)


# ----------------------------------------------------------------------------------------------- DICOM
def dicom_index(root, cache):
    """Map SeriesNumber -> list of (z, file) sorted head-to-foot. Cached as JSON (header-only read)."""
    if os.path.exists(cache):
        return {s: [tuple(t) for t in v] for s, v in jload(cache).items()}
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs if f.upper() != 'DICOMDIR']
    files.sort()

    def hdr(f):
        try:
            d = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=['SeriesNumber', 'ImagePositionPatient', 'PixelSpacing'])
            return str(d.SeriesNumber), float(d.ImagePositionPatient[2]), os.path.relpath(f, root).replace('\\', '/')
        except Exception:
            return None
    with ThreadPoolExecutor(NTHREADS) as ex:
        H = [h for h in ex.map(hdr, files) if h]
    idx = {}
    for s, z, f in H:
        idx.setdefault(s, []).append((z, f))
    for s in idx:
        idx[s].sort(key=lambda t: (-t[0], t[1]))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    jdump(idx, cache)
    return idx


def load_series(root, entries, k0, k1):
    """Read slices k0..k1-1 (head-to-foot) of one series in HU (float32, full matrix)."""
    def rd(e):
        d = pydicom.dcmread(os.path.join(root, e[1]))
        return (d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)), d
    with ThreadPoolExecutor(NTHREADS) as ex:
        R = list(ex.map(rd, entries[k0:k1]))
    d0 = R[0][1]
    z = np.array([e[0] for e in entries[k0:k1]])
    meta = dict(px=float(d0.PixelSpacing[0]), dz=float(np.median(-np.diff(z))), z_top=float(z[0]), z_bot=float(z[-1]),
                org=[float(v) for v in d0.ImagePositionPatient[:2]], n=len(R), shape=list(R[0][0].shape))
    return np.stack([r[0] for r in R]), meta


# ----------------------------------------------------------------------------------------------- registration
def _pcc(r, m, up=10):
    s, _, _ = phase_cross_correlation(np.clip(r, -200, 600), np.clip(m, -200, 600), upsample_factor=up, normalization=None)
    return s


def register_piecewise(ref, mov, slab=64, stride=32):
    """Dynamic alignment: 3D phase cross-correlation on overlapping slabs along k, median-filtered across slabs, linearly
    interpolated to every slice, then applied as a separable (through-plane linear blend + in-plane shift) translation.
    Handles patients whose limb moved differently between phases. Returns (aligned, per-slab table)."""
    K = ref.shape[0]
    if K <= slab:
        cs = [K // 2]
    else:
        cs = list(range(slab // 2, K - slab // 2 + 1, stride))
        if cs[-1] != K - slab // 2: cs.append(K - slab // 2)

    def job(c):
        a, b = max(c - slab // 2, 0), min(c + slab // 2, K)
        return _pcc(ref[a:b], mov[a:b])
    with ThreadPoolExecutor(NTHREADS) as ex:
        S = np.array(list(ex.map(job, cs)), float)
    Sm = ndi.median_filter(S, size=(3, 1), mode='nearest') if len(cs) >= 3 else S
    kk = np.arange(K)
    sk, sy, sx = (np.interp(kk, cs, Sm[:, i]) for i in range(3))
    src = np.clip(kk - sk, 0, K - 1); i0 = np.floor(src).astype(int); i1 = np.minimum(i0 + 1, K - 1); f = (src - i0).astype(np.float32)
    out = np.empty(ref.shape, np.float32)

    def sl(k):
        z = mov[i0[k]] * (1 - f[k]) + mov[i1[k]] * f[k]
        out[k] = ndi.shift(z, (sy[k], sx[k]), order=1, mode='nearest')
    with ThreadPoolExecutor(NTHREADS) as ex:
        list(ex.map(sl, range(K)))
    table = [dict(k_center=int(c), raw=[round(float(v), 2) for v in S[i]], used=[round(float(v), 2) for v in Sm[i]]) for i, c in enumerate(cs)]
    return out, table


def check_alignment(ref, mov_aligned, slab=48, nslab=3):
    """Residual shift (should be ~0) measured on separate slabs after alignment: an independent consistency check."""
    K = ref.shape[0]; res = []
    for c in np.linspace(slab, K - slab, nslab).astype(int):
        a, b = max(c - slab // 2, 0), min(c + slab // 2, K)
        s, _, _ = phase_cross_correlation(np.clip(ref[a:b], -200, 600), np.clip(mov_aligned[a:b], -200, 600), upsample_factor=10, normalization=None)
        res.append([round(float(v), 2) for v in s])
    return res


# ----------------------------------------------------------------------------------------------- masks
def fill2d(m):
    for z in range(m.shape[0]):
        m[z] = ndi.binary_fill_holes(m[z])
    return m


def masks(pre, cta, late, G):
    """Body, bone, deep (subfascial) and muscle masks; enhancement volumes EA and EL (as pipeline_v1 s02)."""
    body = fill2d(largest(ndi.binary_opening(pre > -250, structure=G.box(2))))
    bone = (ndi.gaussian_filter(pre, G.sig(SIG_BONE_MM)) > 180) & body
    bone = ndi.binary_closing(bone, structure=np.ones((3, 3, 3)))
    lab, n = ndi.label(bone); sz = ndi.sum(bone, lab, range(1, n + 1)); bone = np.isin(lab, 1 + np.where(sz > G.vol(2000))[0])
    for z in range(bone.shape[0]):
        bone[z] = ndi.binary_fill_holes(ndi.binary_closing(bone[z], structure=G.box(2)[0]))
    EA = enhancement(cta, pre, G); EL = enhancement(late, pre, G)
    sp1 = ndi.gaussian_filter(pre, G.sig(SIG_FASCIA_MM))
    skin_in = ndi.binary_erosion(body, structure=np.ones((1, 3, 3)), iterations=G.n(3))
    deep = ((sp1 > -15) | bone) & skin_in
    deep = largest(ndi.binary_opening(deep, structure=G.box(1)))
    for z in range(deep.shape[0]):
        deep[z] = ndi.binary_fill_holes(ndi.binary_closing(deep[z], structure=G.box(2)[0]))
    deep &= skin_in
    mus = ndi.binary_erosion(deep, iterations=G.n(4)) & ~ndi.binary_dilation(bone, iterations=G.n(4)) & (sp1 > 35) & (sp1 < 70)
    return dict(body=body, bone=bone, deep=deep, mus=mus, EA=EA, EL=EL, sp1=sp1.astype(np.float32))


# ----------------------------------------------------------------------------------------------- vessel score
def vessel_score(cta, bone, mus, EA, G):
    """W = (T - median_muscle) / robustSD_muscle where EA > 0, T = multiscale Hessian tubularity (pipeline_v1 s03)."""
    W, med, sd, _ = score(tubularity(cta, bone, G), EA, mus)
    return W, dict(scales_mm=list(HESSIAN_MM), T_muscle_median=med, T_muscle_robust_sd=sd, W_vox_gt3=int((W > 3).sum()))
