"""FlapTrace shared helpers: UTF-8 file I/O, physical-millimetre filter scales, 3D Hessian tubularity, grid resampling
and the continuity thresholds used by both pipelines.

Every size in FlapTrace is defined in millimetres. A few morphological radii and size cut-offs were first tuned as
voxel counts on a 0.67 x 0.67 x 0.80 mm runoff CTA. `Grid` keeps those reference counts readable in the code and
converts them to the voxel size of the scan at hand, so a 0.39 mm small-FOV scan is filtered at the same physical scale.

SPDX-License-Identifier: GPL-3.0-only
"""
import json, os, numpy as np, scipy.ndimage as ndi
from concurrent.futures import ThreadPoolExecutor

__version__ = '1.0.0'
NTHREADS = min(16, os.cpu_count() or 4)
REF_PX, REF_DZ = 0.669921875, 0.8                 # reference spacing (mm) at which the voxel counts were tuned

# Gaussian and Hessian scales, in millimetres
SIG_CONTRAST_MM = 0.5                             # arterial and delayed phases: light smoothing, keeps thin vessels
SIG_PRE_MM = 0.8                                  # noncontrast phase: stronger smoothing, less baseline noise
SIG_BONE_MM = 0.35
SIG_FASCIA_MM = 0.7
HESSIAN_MM = (0.5, 0.7, 1.1)

# Longest stretch of weak signal (W < 2) allowed on a traced path, in true 3D millimetres.
# Geometry: on a 0.67 x 0.67 x 0.80 mm grid one full diagonal step is 1.24 mm. A single weak voxel interrupts two steps,
# so it already measures up to 2.48 mm; two weak voxels interrupt three steps, up to 3.72 mm. Grade A (3.2 mm, about
# 2.5 diagonal steps) therefore tolerates one weak voxel in any direction, and two when the path is not fully diagonal.
# Grade B (5.0 mm) is four diagonal steps, that is, up to three weak voxels in any direction.
GAP_A_MM = 3.2
GAP_B_MM = 5.0
W_VESSEL, W_GAP = 3.0, 2.0


def jload(path):
    with open(path, encoding='utf-8') as fh: return json.load(fh)


def jdump(obj, path, **kw):
    with open(path, 'w', encoding='utf-8') as fh: json.dump(obj, fh, **kw)


class Grid:
    """Converts physical sizes, or counts quoted at the reference spacing, to voxels of the current scan."""

    def __init__(self, px, dz):
        self.px, self.dz, self.sp = float(px), float(dz), (float(dz), float(px), float(px))

    def sig(self, mm): return tuple(mm / s for s in self.sp)
    def n(self, ref): return max(1, int(round(ref * REF_PX / self.px)))                       # in-plane length
    def k(self, ref): return int(round(ref * REF_DZ / self.dz))                               # number of slices
    def kf(self, ref): return ref * REF_DZ / self.dz
    def area(self, ref): return ref * (REF_PX / self.px) ** 2                                 # in-plane area
    def vol(self, ref): return ref * (REF_PX / self.px) ** 2 * REF_DZ / self.dz               # volume
    def box(self, r): n = self.n(r); return np.ones((1, 2 * n + 1, 2 * n + 1))                # in-plane square, radius r


def largest(m):
    lab, n = ndi.label(m)
    if n == 0: return m
    return lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))


# ------------------------------------------------------------------------------------------------ subtraction
def enhancement(contrast, pre, grid):
    """Enhancement in HU: lightly smoothed contrast phase minus more strongly smoothed noncontrast phase."""
    return (ndi.gaussian_filter(contrast, grid.sig(SIG_CONTRAST_MM)) - ndi.gaussian_filter(pre, grid.sig(SIG_PRE_MM))).astype(np.float32)


# ------------------------------------------------------------------------------------------------ tubularity
def _mid_eig(a, b, c, d, e, f):
    """Middle eigenvalue of the symmetric 3x3 matrix [[a,d,e],[d,b,f],[e,f,c]] (closed form)."""
    q = (a + b + c) / 3
    p1 = d * d + e * e + f * f
    a_, b_, c_ = a - q, b - q, c - q
    p = np.sqrt((a_ * a_ + b_ * b_ + c_ * c_ + 2 * p1) / 6) + 1e-12
    det = (a_ * (b_ * c_ - f * f) - d * (d * c_ - f * e) + e * (d * f - b_ * e)) / (p * p * p)
    phi = np.arccos(np.clip(det / 2, -1, 1)) / 3
    return 3 * q - (q + 2 * p * np.cos(phi)) - (q + 2 * p * np.cos(phi + 2 * np.pi / 3))


def _tub_block(blk, grid, scales):
    T = np.zeros(blk.shape, np.float32); dz, px, _ = grid.sp
    for s in scales:
        g = ndi.gaussian_filter(blk, grid.sig(s))
        gk, gy, gx = np.gradient(g, dz, px, px)
        hkk, hky, hkx = np.gradient(gk, dz, px, px); hyy, hyx = np.gradient(gy, px, px, axis=(1, 2)); hxx = np.gradient(gx, px, axis=2)
        w = _mid_eig(hkk, hyy, hxx, hky, hkx, hyx)
        T = np.maximum(T, np.where(w < 0, -w, 0).astype(np.float32) * s * s)          # sigma^2-normalised, mm units
    return T


def tubularity(cta, bone, grid, scales=HESSIAN_MM, block=48):
    """Multiscale tubularity T = max over sigma of max(0, -lambda2) * sigma^2, with sigma and derivatives in millimetres.
    Voxels in and next to bone are clamped to 60 HU first, so that cortex does not respond."""
    bd = ndi.binary_dilation(bone, structure=grid.box(1))
    sub = np.clip(cta, -120, None).astype(np.float32); sub[bd] = np.minimum(sub[bd], 60)
    K = sub.shape[0]; T = np.zeros(sub.shape, np.float32); halo = int(np.ceil(4 * max(scales) / grid.dz)) + 3

    def job(a0):
        lo, hi = max(a0 - halo, 0), min(a0 + block + halo, K); n = min(block, K - a0)
        T[a0:a0 + n] = _tub_block(sub[lo:hi], grid, scales)[a0 - lo:a0 - lo + n]
    with ThreadPoolExecutor(NTHREADS) as ex: list(ex.map(job, range(0, K, block)))
    return T


def score(T, EA, mus):
    """Vessel score W: T in robust standard deviations above the median of muscle, zero where nothing enhances."""
    t = T[mus][::7]; med = float(np.median(t)); sd = float(np.median(np.abs(t - med)) * 1.4826)
    return np.where(EA > 0, (T - med) / sd, 0).astype(np.float32), med, sd, t


# ------------------------------------------------------------------------------------------------ path tracing
def path_cost(W):
    return (0.03 + 1 / (1 + np.exp(np.clip((W - W_VESSEL) / 0.75, -30, 30)))).astype(np.float32)


def path_gap(path, w, sp):
    """Step lengths (mm) along a voxel path and the longest continuous stretch with W < 2, both in true 3D millimetres."""
    seg = np.linalg.norm(np.diff(path, axis=0) * np.array(sp), axis=1); cur = mx = 0.0
    for s, weak in zip(seg, (w[:-1] < W_GAP) | (w[1:] < W_GAP)):
        cur = cur + float(s) if weak else 0.0
        mx = max(mx, cur)
    return seg, mx


BAND_MM = 1.4                                     # thickness of the shell under the deep fascia in which exits are sought
EXIT_EA_MIN = 15.0                                # HU; same floor as grade B
EXIT_SEP_MM = 5.5
EXIT_SNAP_MM = 2.5


def fascial_exits(band, cost_to_source, W, sp, sep_mm=EXIT_SEP_MM, snap_mm=EXIT_SNAP_MM):
    """Exit voxels: local minima of the path cost to a source vessel within the fascial band.

    The fat-muscle edge itself answers weakly to the tubularity filter, so band voxels of separate vessels can merge into
    one connected sheet. Taking one exit per connected component would then lose all but one of them. A vessel that
    crosses the fascia is instead a local minimum of the path cost: cheaper to reach than every band voxel within sep_mm. The exit is
    then moved to the strongest vessel score within snap_mm, which is the centre of the vessel rather than its near edge."""
    c = np.where(band, cost_to_source, np.inf).astype(np.float32); r = [int(sep_mm / s) for s in sp]
    zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    ball = (zz * sp[0]) ** 2 + (yy * sp[1]) ** 2 + (xx * sp[2]) ** 2 <= sep_mm ** 2; off = np.argwhere(ball) - np.array(r)
    off = off[np.lexsort(((off * np.array(sp)) ** 2).sum(1)[None])]; off = off[1:]                          # nearest first, without the centre
    pts = np.argwhere(np.isfinite(c)); val = c[tuple(pts.T)]; alive = np.ones(len(pts), bool); shape = np.array(c.shape)
    for o in off:                                                                                        # drop a voxel as soon as a cheaper neighbour is found
        i = np.flatnonzero(alive)
        if not len(i): break
        q = pts[i] + o; ok = ((q >= 0) & (q < shape)).all(1); j = i[ok]; alive[j[c[tuple(q[ok].T)] < val[j]]] = False
    near = off[(((off * np.array(sp)) ** 2).sum(1)) <= snap_mm ** 2]; out = []
    for p in pts[alive]:
        q = np.vstack([p, p + near]); q = q[((q >= 0) & (q < shape)).all(1)]; q = q[np.isfinite(c[tuple(q.T)])]; out.append(tuple(int(v) for v in q[np.argmax(W[tuple(q.T)])]))
    return sorted(set(out))


# ------------------------------------------------------------------------------------------------ resampling
def _lerp(a, c, axis):
    c = np.clip(np.asarray(c, float), 0, a.shape[axis] - 1); i0 = np.floor(c).astype(int); i1 = np.minimum(i0 + 1, a.shape[axis] - 1)
    f = (c - i0).astype(np.float32); f = f.reshape([-1 if i == axis else 1 for i in range(a.ndim)])
    return np.take(a, i0, axis) * (1 - f) + np.take(a, i1, axis) * f


def resample_to_grid(vol, z_src, px_src, org_src, z_dst, px_dst, org_dst, shape_dst, name='series'):
    """Trilinear resampling of an axial series onto another axial grid, using DICOM patient coordinates.
    z_*: slice positions in mm, cranial first. org_*: (x, y) of the first pixel in mm. shape_dst: (rows, columns)."""
    z_src, z_dst = np.asarray(z_src, float), np.asarray(z_dst, float); step = float(np.median(-np.diff(z_src)))
    if z_dst.max() > z_src.max() + 1.5 * step or z_dst.min() < z_src.min() - 1.5 * step:            # edge slices repeat the nearest one
        raise ValueError(f'{name} covers z {z_src.min():.1f} to {z_src.max():.1f} mm but the arterial range needs {z_dst.min():.1f} to {z_dst.max():.1f} mm')
    yy = (org_dst[1] + np.arange(shape_dst[0]) * px_dst - org_src[1]) / px_src
    xx = (org_dst[0] + np.arange(shape_dst[1]) * px_dst - org_src[0]) / px_src
    kk = np.interp(-z_dst, -z_src, np.arange(len(z_src)))
    a = np.stack([_lerp(_lerp(s.astype(np.float32), yy, 0), xx, 1) for s in vol])
    out = np.empty((len(z_dst),) + tuple(shape_dst), np.float32)
    for c in range(0, len(kk), 64): out[c:c + 64] = _lerp(a, kk[c:c + 64], 0)
    return out


def same_grid(a, b):
    """Two series share a grid when slice count, matrix, pixel size, slice spacing and in-plane origin agree. A small
    table offset in z is left to the image-based registration."""
    return (a['n'] == b['n'] and a['shape'] == b['shape'] and abs(a['px'] - b['px']) < 1e-3 and abs(a['dz'] - b['dz']) < 1e-3
            and max(abs(a['org'][i] - b['org'][i]) for i in (0, 1)) < 0.5 * b['px'] and abs(a['z_top'] - b['z_top']) <= 5)
