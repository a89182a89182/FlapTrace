"""FlapTrace, soft-tissue mode: perforator mapping for ALT and DIEP flaps from a triphasic CTA.

    python soft_tissue_pipeline.py CASE.json [OUTDIR]

Modelled on pipeline_v1 (fibula flap): subtraction (EA = CTA - Pre, EL = Late - Pre), multiscale Hessian vessel score W,
minimum-cost tracing, an offline Three.js planner page with embedded axial CTA slice sheets, and a ruler map on the
unrolled skin. No trained model and no random numbers: the same DICOM and case file give byte-identical tables.

Per-case inputs (case JSON): DICOM folder, series numbers, slice range (head-to-foot k on the arterial series), flap type
and options. Landmarks (ASIS, patella, umbilicus, pubic symphysis), the source pedicle and the ALT side are found from the
images and written to the summary for audit. Landmark detection needs both sides of the pelvis in the field of view.

Research prototype. Ranking orders candidates by image continuity; it is not a clinical recommendation.
SPDX-License-Identifier: GPL-3.0-only
"""
import sys, os, time, collections, warnings, numpy as np, scipy.ndimage as ndi
from skimage.graph import MCP_Geometric
from skimage.filters import apply_hysteresis_threshold
from skimage import measure

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import st_core as C


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ============================================================================================ volumes and region setup
class Region:
    """One processing region: crop [k0:k1, y0:y1, x0:x1] of the full arterial-phase grid."""

    def __init__(self, name, k0, k1, y0, y1, x0, x1, px, dz):
        self.name, self.k0, self.k1, self.y0, self.y1, self.x0, self.x1, self.px, self.dz = name, k0, k1, y0, y1, x0, x1, px, dz

    @property
    def sp(self):
        return (self.dz, self.px, self.px)

    def g(self, k, y, x):            # local voxel -> global voxel
        return k + self.k0, y + self.y0, x + self.x0

    def mm(self, k, y, x):           # local voxel -> world mm (x, y, z) used by the 3D page (z up = cranial)
        return np.stack([(np.asarray(x, float) + self.x0) * self.px, (np.asarray(y, float) + self.y0) * self.px,
                         -(np.asarray(k, float) + self.k0) * self.dz], -1)


def body_bbox(pre_full, k0, k1, x_lo=0, x_hi=None, pad=8):
    ny, nx = pre_full.shape[1:]; x_hi = x_hi or nx
    m = pre_full[k0:k1:4, :, x_lo:x_hi] > -250
    m = ndi.binary_opening(m, structure=np.ones((1, 5, 5)))
    m = C.largest(m)
    ys, xs = np.where(m.any(0))
    return max(ys.min() - pad, 0), min(ys.max() + pad + 1, ny), max(xs.min() + x_lo - pad, x_lo), min(xs.max() + x_lo + pad + 1, x_hi)


def prepare_region(R, full):
    """Crop, piecewise-register (noncontrast and delayed onto arterial), masks, vessel score."""
    t = time.perf_counter()
    sl = (slice(R.k0, R.k1), slice(R.y0, R.y1), slice(R.x0, R.x1))
    cta = np.ascontiguousarray(full['cta'][sl]); pre0 = np.ascontiguousarray(full['pre'][sl]); late0 = np.ascontiguousarray(full['late'][sl])
    pre, tab_p = C.register_piecewise(cta, pre0); late, tab_l = C.register_piecewise(cta, late0); del pre0, late0
    reg = dict(pre_to_cta=tab_p, late_to_cta=tab_l, residual_pre=C.check_alignment(cta, pre, nslab=3), residual_late=C.check_alignment(cta, late, nslab=3))
    G = C.Grid(R.px, R.dz); M = C.masks(pre, cta, late, G)
    W, wl = C.vessel_score(cta, M['bone'], M['mus'], M['EA'], G)
    e = M['EA'][M['mus']]; med = float(np.median(e)); mad = float(np.median(np.abs(e - med)) * 1.4826)
    M.update(W=W, cta=cta, pre=pre)
    M['din'] = ndi.distance_transform_edt(M['deep'], sampling=R.sp).astype(np.float32)
    info = dict(region=R.name, crop_kyx=[R.k0, R.k1, R.y0, R.y1, R.x0, R.x1], registration=reg, vessel=wl,
                EA_muscle_median=med, EA_muscle_robust_sd=mad, seconds=round(time.perf_counter() - t, 1))
    log(f'  region {R.name}: {cta.shape} prepared in {info["seconds"]} s')
    return M, info


# ============================================================================================ landmarks
def body2d(sl, all_parts=False, amin=3000):
    """Body in one slice. all_parts: every compact component > 3000 px (both legs); the thin CT table arc is rejected
    by its low fill ratio."""
    m = ndi.binary_opening(sl > -250, structure=np.ones((5, 5)))
    if not all_parts: return C.largest(m)
    lab, n = ndi.label(m); keep = []
    for i, o in enumerate(ndi.find_objects(lab)):
        a = int((lab[o] == i + 1).sum()); box = (o[0].stop - o[0].start) * (o[1].stop - o[1].start)
        if a > amin and a / box > 0.35: keep.append(i + 1)
    return np.isin(lab, keep)


def bone_full(pre_full, k0, k1, G, big=20000):
    """Bone (> 180 HU) inside the body (CT table excluded), components above `big` reference voxels only (cables, leads dropped)."""
    v = pre_full[k0:k1].astype(np.float32)
    b = ndi.gaussian_filter(v, (0, 0.4 / G.px, 0.4 / G.px)) > 180
    for i in range(b.shape[0]): b[i] &= body2d(v[i], True, G.area(3000))
    lab, n = ndi.label(b); sz = ndi.sum(b, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.where(sz > G.vol(big))[0])


def midline_x(pre_full, k0, k1):
    return float(np.mean([ndi.center_of_mass(body2d(s))[1] for s in pre_full[k0:k1:6]]))


def find_asis(pre_full, xmid, side, G, k_lo, k_hi, lat_mm=85):
    """ASIS: most anterior point of the iliac crest's anterior end (bone > lat_mm from the midline) above the pubis."""
    px = G.px; b = bone_full(pre_full, k_lo, k_hi, G)
    lat = (np.arange(pre_full.shape[2])[None, None, :] - xmid) * (1 if side == 'left' else -1) * px
    b &= lat > lat_mm
    ks, ys, xs = np.nonzero(b)
    i = np.lexsort((xs, ks, ys))[0]
    return [int(ks[i] + k_lo), int(ys[i]), int(xs[i])]


def find_patella(pre_full, side, xmid, G, k_lo, k_hi):
    """Patella: bone component anterior to the femur in the knee region; returns centroid and superior pole."""
    b = bone_full(pre_full, k_lo, k_hi, G)
    half = np.zeros(pre_full.shape[2], bool); half[int(xmid):] = True
    if side == 'right': half = ~half
    b &= half[None, None, :]
    lab, n = ndi.label(b, structure=np.ones((3, 3, 3)))
    best = None
    for i, o in enumerate(ndi.find_objects(lab)):
        m = lab[o] == i + 1; v = int(m.sum())
        if v < G.vol(5000) or v > G.vol(250000): continue
        pts = np.argwhere(m) + [o[0].start, o[1].start, o[2].start]
        c = pts.mean(0); ext_k = (o[0].stop - o[0].start)
        if ext_k * G.dz > 110 or o[0].start == 0 or o[0].stop == b.shape[0]: continue   # femur / tibia / table run through the window
        if best is None or c[1] < best[0][1]:
            best = (c, pts)
    if best is None: return None
    c, pts = best; top = pts[pts[:, 0] <= pts[:, 0].min() + 3].mean(0)
    return dict(center=[float(c[0] + k_lo), float(c[1]), float(c[2])], sup_pole=[float(top[0] + k_lo), float(top[1]), float(top[2])])


def find_umbilicus(pre_full, xmid, k_lo, k_hi, px):
    """Umbilicus: deepest notch of the anterior skin line at the midline (depth relative to +-15..30 mm columns)."""
    best = (-1, None)
    for k in range(k_lo, k_hi):
        b = pre_full[k] > -250
        b = C.largest(ndi.binary_opening(b, structure=np.ones((5, 5))))
        cols = np.arange(int(xmid - 40 / px), int(xmid + 40 / px))
        top = np.array([np.argmax(b[:, x]) if b[:, x].any() else 999 for x in cols], float)
        for j in range(len(cols)):
            x = cols[j]
            if abs(x - xmid) > 25 / px: continue
            side_cols = [j2 for j2 in range(len(cols)) if 15 / px <= abs(cols[j2] - x) <= 30 / px]
            ref = np.median(top[side_cols])
            d = (top[j] - ref) * px
            if d > best[0]: best = (d, [k, int(top[j]), int(x)])
    return best[1], round(float(best[0]), 1)


def find_pubis(pre_full, xmid, G, k_lo, k_hi):
    """Upper border of the pubic symphysis: first slice with bone within 15 mm of the midline lying in the anterior
    40% of the body's antero-posterior extent (excludes vertebrae and sacrum)."""
    px = G.px; b = bone_full(pre_full, k_lo, k_hi, G, big=3000)
    x0, x1 = int(xmid - 15 / px), int(xmid + 15 / px)
    for k in range(b.shape[0]):
        ys, xs = np.nonzero(b[k, :, x0:x1])
        if len(ys) < G.area(15): continue
        by = np.nonzero(body2d(pre_full[k_lo + k]).any(1))[0]
        if ys.min() < by.min() + 0.4 * (by.max() - by.min()):
            j = int(np.argmin(ys)); return [int(k + k_lo), int(ys[j]), int(xs[j] + x0)]
    return None


def femur_track(bone, kstart, G):
    """Femur centroid per slice: largest bone component at kstart, tracked up/down by nearest centroid."""
    K = bone.shape[0]; F = np.full((K, 2), np.nan)
    lab, n = ndi.label(bone[kstart]); sz = ndi.sum(bone[kstart], lab, range(1, n + 1))
    F[kstart] = ndi.center_of_mass(bone[kstart], lab, int(np.argmax(sz)) + 1)
    for dz in (-1, 1):
        prev = F[kstart]; parea = sz.max(); k = kstart + dz
        while 0 <= k < K:
            lab, n = ndi.label(bone[k])
            if n:
                cs = ndi.center_of_mass(bone[k], lab, range(1, n + 1)); a = ndi.sum(bone[k], lab, range(1, n + 1))
                d = [np.hypot(c[0] - prev[0], c[1] - prev[1]) for c in cs]; i = int(np.argmin(d))
                if d[i] < 8 / G.px and a[i] < 2.5 * parea:
                    F[k] = cs[i]; prev = cs[i]; parea = a[i]
            k += dz
    ok = ~np.isnan(F[:, 0]); kk = np.arange(K)
    for j in range(2): F[:, j] = np.interp(kk, kk[ok], F[ok, j])
    return ndi.median_filter(F, size=(9, 1), mode='nearest')


# ============================================================================================ path helpers
def mcp_path(cost, sp, start, ends):
    """Minimum-cost path from start to the cheapest of `ends` (list of voxels). Returns path start->end or None."""
    m = MCP_Geometric(cost, sampling=sp, fully_connected=True)
    c, _ = m.find_costs([tuple(start)], [tuple(e) for e in ends])
    e = np.array(ends); ce = c[e[:, 0], e[:, 1], e[:, 2]]
    if not np.isfinite(ce).any(): return None
    j = int(np.argmin(ce)); return np.array(m.traceback(tuple(e[j])))


def path_len(p, sp):
    return float(np.linalg.norm(np.diff(np.asarray(p, float), axis=0) * np.array(sp), axis=1).sum()) if len(p) > 1 else 0.0


vessel_cost = C.path_cost


def comp_centerline(mask, W, sp):
    """Centreline of a tubular component: MCP inside the component from its most cranial to most caudal voxel."""
    pts = np.argwhere(mask); o0 = pts.min(0); o1 = pts.max(0) + 1
    sub = mask[o0[0]:o1[0], o0[1]:o1[1], o0[2]:o1[2]]; w = W[o0[0]:o1[0], o0[1]:o1[1], o0[2]:o1[2]]
    cost = np.where(sub, 1.0 / (1.0 + np.maximum(w, 0)), np.inf).astype(np.float32)
    lp = pts - o0; a = lp[np.lexsort((lp[:, 2], lp[:, 1], lp[:, 0]))[0]]; b = lp[np.lexsort((lp[:, 2], lp[:, 1], -lp[:, 0]))[0]]
    p = mcp_path(cost, sp, a, [b])
    return (p + o0) if p is not None else None


def track_slices(EA, W, start, dz, kend, thr, r=2, wmin=1.5):
    """Slice-by-slice follower (pipeline_v1 s04): max enhancement in a (2r+1)^2 window, stops below thr."""
    k, y, x = start; out = []
    while k != kend:
        if not (r <= y < EA.shape[1] - r and r <= x < EA.shape[2] - r): break
        k += dz; w = EA[k, y - r:y + r + 1, x - r:x + r + 1]; i = np.unravel_index(np.argmax(w), w.shape)
        if w[i] < thr or W[k, y - r + i[0], x - r + i[1]] < wmin: break
        y, x = y - r + i[0], x - r + i[1]; out.append((k, int(y), int(x)))
    return out


def big_trunks(M, R, rmin_mm=2.6, ea_min=150):
    v = (M['EA'] > ea_min) & M['body'] & ~M['bone']
    d = ndi.distance_transform_edt(v, sampling=R.sp)
    core = d >= rmin_mm
    return ndi.binary_dilation(core, iterations=2) & v, core


def caliber(M, R, path, ea_min=120):
    """Lumen radius (mm) along a path from the distance transform of EA > ea_min (local, cheap)."""
    p = np.asarray(path); o0 = np.maximum(p.min(0) - 6, 0); o1 = np.minimum(p.max(0) + 7, M['EA'].shape)
    v = M['EA'][o0[0]:o1[0], o0[1]:o1[1], o0[2]:o1[2]] > ea_min
    d = ndi.distance_transform_edt(v, sampling=R.sp); q = p - o0
    d = ndi.maximum_filter(d, size=3)
    return d[q[:, 0], q[:, 1], q[:, 2]]


def rank_components(V, M, R, extra=None):
    lab, n = ndi.label(V, structure=np.ones((3, 3, 3))); res = []
    for i, o in enumerate(ndi.find_objects(lab)):
        if o is None: continue
        ext = (o[0].stop - o[0].start) * R.dz
        if ext < 25 or len(np.flatnonzero(lab[o] == i + 1)) / (o[0].stop - o[0].start) > 80: continue
        m = lab[o] == i + 1; pts = np.argwhere(m) + [o[0].start, o[1].start, o[2].start]
        per_slice = len(pts) / (o[0].stop - o[0].start)
        ea = float(M['EA'][tuple(pts.T)].mean()); el = float(M['EL'][tuple(pts.T)].mean())
        score = ext * float(np.clip(ea / 60, 0.3, 1.5)) / (1 + max(per_slice - 40, 0) / 40)
        if extra: score *= extra(pts)
        res.append(dict(id=i + 1, score=round(score, 1), ext_mm=round(ext, 1), k=[int(o[0].start + R.k0), int(o[0].stop + R.k0)],
                        yx=[round(float(pts[:, 1].mean() + R.y0)), round(float(pts[:, 2].mean() + R.x0))], meanEA=round(ea), meanEL=round(el), n=len(pts)))
    res.sort(key=lambda r: (-r['score'], r['id']))
    return res, lab


def arterial_excess(ea, el):
    """A minus V in HU. Negative delayed enhancement is a subtraction artefact, so it counts as zero and cannot raise A-V."""
    return int(round(ea - max(0.0, el)))


def phase_dominance(ea, el):
    """Arterial vs venous dominance from mean arterial (EA) and delayed (EL) enhancement. A clearly negative EL means the
    delayed phase is locally misregistered (bowel / limb motion), so no call is made."""
    if el < -20 or ea < 10: return 'indeterminate'
    if ea >= 1.15 * el and ea - el >= 15: return 'arterial'
    if el >= 1.15 * ea and el - ea >= 15: return 'venous'
    return 'mixed'


# ============================================================================================ skin frame
class SkinFrame:
    """Unrolled skin coordinates: for slice k, arc length along the body contour from a reference point (where the ray
    centre(k) + t*dir(k) leaves the skin), signed by SIGN; plus a longitudinal coordinate function."""

    def __init__(self, body, R, center, direction, sign_fn, long_fn):
        self.body, self.R, self.Cc, self.r, self.long = body, R, center, direction, long_fn; self.cache = {}
        kmid = body.shape[0] // 2; cc, s, i0 = self.contour(kmid)
        j = (i0 + 6) % len(cc); self.SIGN = 1 if sign_fn(cc[j], cc[i0]) else -1

    def contour(self, k):
        if k not in self.cache:
            cs = measure.find_contours(np.pad(self.body[k], 1).astype(float), 0.5)
            cc = max(cs, key=len) - 1
            if 0.5 * np.sum(cc[:-1, 1] * cc[1:, 0] - cc[1:, 1] * cc[:-1, 0]) < 0: cc = cc[::-1]
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(cc, axis=0).T) * self.R.px)])
            d = cc - self.Cc[k]; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            self.cache[k] = (cc, s, int(np.argmax(d @ self.r[k])))
        return self.cache[k]

    def arc(self, k, ys, xs):
        k = int(np.clip(k, 0, self.body.shape[0] - 1)); cc, s, i0 = self.contour(k); L = s[-1]
        ys, xs = np.atleast_1d(ys), np.atleast_1d(xs)
        i1 = ((cc[None, :, 0] - ys[:, None]) ** 2 + (cc[None, :, 1] - xs[:, None]) ** 2).argmin(1)
        return ((s[i1] - s[i0] + L / 2) % L - L / 2) * self.SIGN, cc[i1]

    def ref_point(self, k):
        cc, s, i0 = self.contour(int(k)); return cc[i0]


# ============================================================================================ perforator detection
def detect_perforators(M, R, src, names, allowed, band_region, frame, opts, accept=lambda c: True):
    """pipeline_v1 s06 generalised. src: uint8 label volume of source-vessel voxels (index into names).
    allowed: voxels the subfascial path may use. band_region: where a fascial exit may be. accept: anatomical
    plausibility test applied to every candidate, with its skin coordinates, before duplicates are merged."""
    sp = R.sp; W, EA, EL = M['W'], M['EA'], M['EL']; G = C.Grid(R.px, R.dz)
    skin_in = ndi.binary_erosion(M['body'], structure=np.ones((1, 3, 3)), iterations=G.n(2))
    deep_d = ndi.binary_dilation(M['deep'], structure=np.ones((1, 3, 3))) & skin_in
    cost = vessel_cost(W); cost[~(deep_d & allowed) | M['bone']] = np.inf
    seeds = np.argwhere((src > 0) & np.isfinite(cost))
    m1 = MCP_Geometric(cost, sampling=sp, fully_connected=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        c1, _ = m1.find_costs([tuple(s) for s in seeds], max_cumulative_cost=opts.get('max_cost', 60.0))
    din = M['din']; dout = ndi.distance_transform_edt(~M['deep'], sampling=sp)
    band = deep_d & (din <= C.BAND_MM) & (W > C.W_VESSEL) & (EA >= C.EXIT_EA_MIN) & np.isfinite(c1) & band_region
    band &= ndi.distance_transform_edt(src == 0, sampling=sp) >= 8                       # a trunk lying under the fascia is not an exit
    Vout = (W > 3) & skin_in & ~M['bone'] & ~M['deep']; lo, no = ndi.label(Vout, structure=np.ones((3, 3, 3)))
    osz = ndi.sum(Vout, lo, range(1, no + 1)) if no else []
    sp1 = M['sp1']; raw = []
    exits = C.fascial_exits(band, c1, W, sp)
    for p in exits:
        path = np.array(m1.traceback(p)); w = W[tuple(path.T)]; seg, gap_mx = C.path_gap(path, w, sp); L = float(seg.sum())
        if L < 6: continue
        cum = np.concatenate([[0], np.cumsum(seg)]); j = np.searchsorted(cum, L - 10)
        approach = float(din[tuple(path[max(j, 0)])] - din[p])
        n3 = G.n(3); nbh = lo[max(p[0] - 2, 0):p[0] + 3, max(p[1] - n3, 0):p[1] + n3 + 1, max(p[2] - n3, 0):p[2] + n3 + 1]; ids = np.unique(nbh[nbh > 0])
        ov = int(round(max([osz[q - 1] for q in ids], default=0) / G.vol(1)))                # in reference voxels (0.36 mm3)
        # course: fat fraction around the last 25 mm of the subfascial path (noncontrast HU, 5x5 in-plane median)
        jj = np.searchsorted(cum, L - 25); tail = path[max(jj, 0):]
        n2 = G.n(2); fat = [float(np.median(sp1[q[0], max(q[1] - n2, 0):q[1] + n2 + 1, max(q[2] - n2, 0):q[2] + n2 + 1]) < -20) for q in tail]
        ea = float(EA[tuple(path.T)].mean()); el = float(EL[tuple(path.T)].mean())
        s0 = tuple(path[0])
        raw.append(dict(pt=list(p), src=names[src[s0]], join=[int(v) for v in s0], len_mm=round(L, 1), frac=round(float((w > 3).mean()), 2),
                        gap_mm=round(gap_mx, 1), meanEA=int(round(ea)), meanEL=int(round(el)), AV=arterial_excess(ea, el), dominance=phase_dominance(ea, el),
                        endEA=int(EA[tuple(path[-8:].T)].mean()), approach_mm=round(approach, 1), out_vox=ov, fat_frac=round(float(np.mean(fat)), 2),
                        path=path.tolist()))

    def grade(c):
        """Soft-tissue grading: pipeline_v1 continuity criteria plus enhancement and a visible subcutaneous continuation,
        because thigh and abdominal muscle texture alone exceeds W > 3 along long paths. Grade A also needs a usable
        delayed phase that does not point to a vein: indeterminate and venous paths stop at grade B."""
        if (c['frac'] >= 0.9 and c['gap_mm'] <= C.GAP_A_MM and c['endEA'] >= 60 and c['approach_mm'] >= 1.5 and c['out_vox'] >= 15 and c['meanEA'] >= 60
                and c['AV'] >= 20 and c['dominance'] in ('arterial', 'mixed')): return 'A'
        if c['frac'] >= 0.8 and c['gap_mm'] <= C.GAP_B_MM and c['endEA'] >= 30 and c['out_vox'] >= 8 and c['meanEA'] >= 40: return 'B'
        if c['frac'] >= 0.7 and c['gap_mm'] <= 8 and c['meanEA'] >= 25 and c['src'] in opts['flap_srcs']: return 'C'
    L_ = []
    for c in raw:
        if not (opts.get('min_len', 8) <= c['len_mm'] <= opts['max_len']): continue
        g = grade(c)
        if g:
            c['grade'] = g; c['score'] = round('ABC'.index(g) * 10 - c['frac'] * 3 + c['gap_mm'] * 0.2 - min(c['endEA'], 150) / 100, 3); L_.append(c)
    L_ = [c for c in L_ if c['src'] in opts['flap_srcs'] or c['grade'] == 'A']     # other sources: grade A only, as context
    for c in L_:
        k, y, x = c['pt']; d, sk = frame.arc(k, [y], [x])
        c['v_mm'] = round(float(d[0]), 1); c['skin_yx'] = [float(sk[0, 0]), float(sk[0, 1])]
        c['depth_mm'] = round(float(np.hypot(sk[0, 0] - y, sk[0, 1] - x) * R.px), 1)
        c['u_mm'] = round(float(frame.long(k, sk[0, 0], sk[0, 1])), 1)
        c['manual_check'] = c['dominance'] in ('indeterminate', 'venous')
    ok = sorted([c for c in L_ if accept(c)], key=lambda c: (c['score'], c['pt'])); keep = []
    for c in ok:
        q = np.array(c['pt']) * sp
        if any(np.linalg.norm(q - np.array(r['pt']) * sp) < opts.get('dedupe_mm', 12) for r in keep): continue
        keep.append(c)
    keep.sort(key=lambda c: (c['u_mm'], c['v_mm']))
    for i, c in enumerate(keep): c['id'] = i + 1
    stats = dict(seeds=int(len(seeds)), fascial_exits=len(exits), raw=len(raw), graded=len(L_), anatomically_plausible=len(ok), kept=len(keep),
                 by_src_grade=dict(sorted(collections.Counter(f"{c['src']}:{c['grade']}" for c in keep).items())))
    return keep, stats


# ============================================================================================ QA image
def qa_image(M, R, ped, perfs, flap_srcs, path, marks_g=()):
    """Audit picture: anterior-half coronal MIP of W with the detected pedicle and perforator exits."""
    from PIL import Image, ImageDraw
    os.makedirs(os.path.dirname(path), exist_ok=True)
    yc = int(np.median(np.nonzero(M['deep'].any((0, 2)))[0]))
    Wm = np.where(M['body'][:, :yc], M['W'][:, :yc], 0).max(1)
    im = Image.fromarray((np.clip(Wm / 15, 0, 1) * 255).astype(np.uint8)).convert('RGB')
    im = im.resize((im.width * 2, int(round(im.height * 2 * R.dz / R.px))))
    fy = im.height / Wm.shape[0]; fx = im.width / Wm.shape[1]; d = ImageDraw.Draw(im)
    for k, y, x in np.asarray(ped): d.ellipse([x * fx - 1, k * fy - 1, x * fx + 1, k * fy + 1], fill=(255, 60, 60))
    for c in perfs:
        k, y, x = c['pt']; col = (60, 255, 60) if c['src'] in flap_srcs else (150, 150, 150); r = {'A': 5, 'B': 3, 'C': 2}[c['grade']]
        d.ellipse([x * fx - r, k * fy - r, x * fx + r, k * fy + r], outline=col, width=2)
        if c['grade'] == 'A' and c['src'] in flap_srcs: d.text((x * fx + 6, k * fy - 6), str(c['id']), fill=col)
    for m in marks_g:
        k, y, x = m[0] - R.k0, m[1], m[2] - R.x0; d.rectangle([x * fx - 5, k * fy - 5, x * fx + 5, k * fy + 5], outline=(80, 160, 255), width=2)
    im.save(path)


# ============================================================================================ ALT
def alt_side(full, meta, cfg, side, xmid, px, dz):
    FLAP_SRCS = ('LCFA', 'LCFA-d')
    t0 = time.perf_counter()
    k0, k1 = cfg['k_range']
    x_lo, x_hi = (0, int(xmid)) if side == 'right' else (int(xmid), full['pre'].shape[2])
    y0, y1, x0, x1 = body_bbox(full['pre'], k0, k1, x_lo, x_hi)
    R = Region(f'ALT_{side}', k0, k1, y0, y1, x0, x1, px, dz); G = C.Grid(px, dz)
    M, info = prepare_region(R, full)
    lat = 1 if side == 'left' else -1
    # --- landmarks
    kmid = (k1 - k0) // 2
    F = femur_track(M['bone'], kmid, G)
    pub = find_pubis(full['pre'], xmid, G, max(k0 - G.k(60), 0), k0 + G.k(100))
    kp_ = pub[0] if pub else k0 + 20
    asis = find_asis(full['pre'], xmid, side, G, max(kp_ - G.k(200), 0), kp_)
    pat = find_patella(full['pre'], side, xmid, G, k1 - G.k(140), min(k1 + G.k(160), full['pre'].shape[0]))
    if pat is None: raise RuntimeError('patella not found')
    A = np.array(asis, float) * [dz, px, px]; P = np.array(pat['sup_pole'], float) * [dz, px, px]
    ax_len = float(np.linalg.norm(P - A)); ax_u = (P - A) / ax_len

    def long_fn(k, y, x):     # local voxel -> mm along ASIS->patella axis
        q = np.array([(k + R.k0) * dz, (y + R.y0) * px, (x + R.x0) * px]); return float((q - A) @ ax_u)

    def axis_at(kg):          # global k -> (y, x) global of the axis line
        t = (kg * dz - A[0]) / (P[0] - A[0]); q = A + t * (P - A); return q[1] / px, q[2] / px
    Kn = R.k1 - R.k0
    axyx = np.array([axis_at(k + R.k0) for k in range(Kn)]) - [R.y0, R.x0]
    r = axyx - F; r /= np.linalg.norm(r, axis=1, keepdims=True); r = ndi.gaussian_filter1d(r, G.kf(12), axis=0, mode='nearest'); r /= np.linalg.norm(r, axis=1, keepdims=True)
    frame = SkinFrame(M['body'], R, ndi.gaussian_filter1d(F, G.kf(6), axis=0, mode='nearest'), r,
                      lambda a, b: (a[1] - b[1]) * lat > 0, lambda k, y, x: long_fn(k, y, x))
    k_of = lambda frac: int(np.clip(round((A[0] + frac * (P[0] - A[0])) / dz) - R.k0, 0, Kn - 1))
    # --- sector: anterior (0 deg) to lateral (+90) around the femur, |angle| limits from the case file
    yy, xx = np.mgrid[:M['W'].shape[1], :M['W'].shape[2]]
    a_lo, a_hi = cfg.get('lcfa_sector_deg', [-35, 110])
    def sector(lo_deg, hi_deg, rmin_mm):
        S = np.zeros(M['W'].shape, bool)
        for k in range(Kn):
            dy = yy - F[k, 0]; dx = (xx - F[k, 1]) * lat
            ang = np.degrees(np.arctan2(dx, -dy)); S[k] = (ang >= lo_deg) & (ang <= hi_deg) & (np.hypot(dy, dx) * px >= rmin_mm)
        return S
    S = sector(a_lo, a_hi, 12)
    kb0, kb1 = k_of(cfg.get('lcfa_search_frac', [0.12, 0.65])[0]), k_of(cfg.get('lcfa_search_frac', [0.12, 0.65])[1])
    bd = ndi.binary_dilation(M['bone'], iterations=G.n(3))
    Vs = np.zeros(M['W'].shape, bool)
    Vs[kb0:kb1] = apply_hysteresis_threshold(np.where(M['deep'][kb0:kb1] & S[kb0:kb1] & ~bd[kb0:kb1], M['W'][kb0:kb1], 0), 3.5, 8)
    ranks, lab = rank_components(Vs, M, R)
    if not ranks: raise RuntimeError('no LCFA candidate')
    best = ranks[0]; comp = lab == best['id']
    cl = comp_centerline(comp, M['W'], R.sp)
    # distal extension by slice tracking
    thr = max(40.0, 0.4 * best['meanEA'])
    dist = track_slices(M['EA'], M['W'], tuple(cl[-1]), 1, Kn - 1, thr)
    desc = np.concatenate([cl, np.array(dist, int).reshape(-1, 3)]) if dist else cl
    # proximal: minimum-cost path from the top of the descending branch to the femoral/profunda trunk
    trunk, core = big_trunks(M, R)
    ktop = int(desc[0][0]); core[max(ktop - 5, 0):] = False; core[:max(ktop - G.k(180), 0)] = False
    log(f'  ALT {side}: ASIS {asis}, patella {pat["sup_pole"]}, LCFA-d candidate {best}, ktop_local {ktop}')
    ends = np.argwhere(core)
    cost = vessel_cost(M['W']); cost[~M['body'] | M['bone']] = np.inf
    lo_k = max(ktop - G.k(190), 0); sub = cost[lo_k:ktop + 6]
    pp = mcp_path(sub, R.sp, desc[0] - [lo_k, 0, 0], [e - [lo_k, 0, 0] for e in ends]) if len(ends) else None
    if pp is None: raise RuntimeError('LCFA origin path not found')
    pp = (pp + [lo_k, 0, 0])[::-1]                                     # origin (trunk) -> top of descending branch
    intr = trunk[tuple(pp.T)]; j0 = int(np.where(intr)[0].max()) + 1 if intr.any() else 0
    j0 = min(j0, len(pp) - 2)
    prox = pp[j0:]; source_trunk = pp[:j0 + 1]
    ped = np.concatenate([prox, desc[1:]])
    seg = np.array(['LCFA'] * len(prox) + ['LCFA-d'] * (len(desc) - 1))
    # --- source labels: LCFA proximal (1), descending (2), other femoral/profunda trunks (3)
    names = ['', 'LCFA', 'LCFA-d', 'FEM']
    src = np.zeros(M['W'].shape, np.uint8)
    src[core | (trunk & (ndi.distance_transform_edt(~trunk) < 1))] = 3
    pedm = np.zeros(M['W'].shape, bool); pedm[tuple(ped.T)] = True
    for nm, idx in (('LCFA', 1), ('LCFA-d', 2)):
        q = ped[seg == nm]; m = np.zeros(M['W'].shape, bool); m[tuple(q.T)] = True
        m = ndi.binary_dilation(m, structure=np.ones((1, 3, 3))) & (M['W'] > 2); m[tuple(q.T)] = True; src[m] = idx
    allowed = np.ones(M['W'].shape, bool)
    band_region = np.zeros(M['W'].shape, bool)
    f0, f1 = cfg.get('band_frac', [0.12, 0.92]); band_region[k_of(f0):k_of(f1)] = True
    band_region &= sector(*cfg.get('band_sector_deg', [-60, 160]), 0)
    # anterolateral skin paddle: exits from 45 mm medial to 90 mm lateral of the ASIS-patella line, subfascial path up to 95 mm
    v0, v1 = cfg.get('skin_offset_mm', [-45, 90])
    perfs, st = detect_perforators(M, R, src, names, allowed, band_region, frame, dict(cfg, max_len=cfg.get('max_len', 95), flap_srcs=FLAP_SRCS), lambda c: v0 <= c['v_mm'] <= v1)
    # pedicle geometry for each perforator
    ped_mm = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ped, axis=0) * np.array(R.sp), axis=1))])
    for c in perfs:
        j = np.array(c['join']); d = np.linalg.norm((ped - j) * np.array(R.sp), axis=1); i = int(np.argmin(d))
        c['ped_join_mm'] = round(float(ped_mm[i]), 1) if d[i] < 4 else None
        c['pedicle_total_mm'] = round(float(ped_mm[i] + c['len_mm']), 1) if d[i] < 4 else None
        c['course'] = 'septocutaneous' if c['fat_frac'] >= 0.5 else 'musculocutaneous'
        c['u_from_mid_mm'] = round(c['u_mm'] - ax_len / 2, 1)
    alt_c = [c for c in perfs if c['src'] in ('LCFA', 'LCFA-d')]
    cal = caliber(M, R, ped)
    ea_p = float(M['EA'][tuple(ped.T)].mean()); el_p = float(M['EL'][tuple(ped.T)].mean())
    # side choice: clarity of the descending pedicle (vessel continuity x arterial contrast x length) + best 5 ALT perforators
    dsc = desc; wfrac = float((M['W'][tuple(dsc.T)] > 3).mean()); dlen = path_len(dsc, R.sp)
    clarity = wfrac * float(np.clip((ea_p - el_p) / 100, 0, 1.5)) * min(dlen / 150, 1.5)
    top5 = sorted(alt_c, key=lambda c: c['score'])[:5]
    score = 10 * clarity + sum({'A': 3, 'B': 1, 'C': 0.2}[c['grade']] for c in top5)
    res = dict(side=side, R=R, M=M, info=info, frame=frame, perfs=perfs, stats=st, score=round(score, 2), names=names, clarity=dict(wfrac=round(wfrac, 2), desc_len_mm=round(dlen, 1), clarity=round(clarity, 3)),
               pedicle=dict(path=ped.tolist(), seg=seg.tolist(), trunk=source_trunk.tolist(), length_mm=round(float(ped_mm[-1]), 1),
                            origin_k=int(ped[0][0] + R.k0), desc_k=[int(desc[0][0] + R.k0), int(desc[-1][0] + R.k0)],
                            caliber_origin_mm=round(float(2 * np.median(cal[:10])), 1), meanEA=round(ea_p), meanEL=round(el_p),
                            AV=arterial_excess(ea_p, el_p), dominance=phase_dominance(ea_p, el_p), candidates=ranks[:4]),
               landmarks=dict(ASIS=asis, patella=pat, pubis=pub, axis_len_mm=round(ax_len, 1), midline_x=round(xmid, 1)),
               F=F, axis=dict(A=A.tolist(), P=P.tolist()), seconds=round(time.perf_counter() - t0, 1))
    qa_image(M, R, ped, perfs, ('LCFA', 'LCFA-d'), os.path.join(cfg['_out'], 'qa', f'alt_{side}_qa.png'), [asis, pat['sup_pole']])
    log(f'  ALT {side}: pedicle {res["pedicle"]["length_mm"]} mm, {len(perfs)} perforators ({len(alt_c)} LCFA), score {res["score"]}, {res["seconds"]} s')
    return res


# ============================================================================================ DIEP
def diep_run(full, meta, cfg, px, dz):
    FLAP_SRCS = ('DIEA-R', 'DIEA-L')
    t0 = time.perf_counter()
    k0, k1 = cfg['k_range']
    xmid = midline_x(full['pre'], k0, k1)
    y0, y1, x0, x1 = body_bbox(full['pre'], k0, k1)
    y1 = min(y1, int(y0 + cfg.get('max_depth_mm', 190) / px))       # anterior part only: wall, pelvis vessels
    R = Region('DIEP', k0, k1, y0, y1, x0, x1, px, dz); G = C.Grid(px, dz)
    # landmarks (global)
    umb, umb_depth = find_umbilicus(full['pre'], xmid, k0, min(k0 + int(cfg.get('umbilicus_search_mm', 220) / dz), k1), px)
    pub = find_pubis(full['pre'], xmid, G, umb[0] + int(60 / dz), k1)
    asis = {s: find_asis(full['pre'], xmid, s, G, k0, pub[0] if pub else k1) for s in ('right', 'left')}
    M, info = prepare_region(R, full)
    Kn = R.k1 - R.k0; xm = xmid - R.x0
    ku = umb[0] - R.k0; kp = (pub[0] - R.k0) if pub else Kn - 1
    Cy = np.array([ndi.center_of_mass(M['body'][k])[0] for k in range(Kn)]); Cy = ndi.gaussian_filter1d(Cy, G.kf(6), mode='nearest')
    center = np.stack([Cy, np.full(Kn, xm)], 1); dirs = np.tile([-1.0, 0.0], (Kn, 1))
    frame = SkinFrame(M['body'], R, center, dirs, lambda a, b: a[1] > b[1], lambda k, y, x: (k - ku) * dz)
    yy, xx = np.mgrid[:M['W'].shape[1], :M['W'].shape[2]]
    ant = yy[None] < Cy[:, None, None]
    off = np.abs(xx - xm)[None] * px
    bd = ndi.binary_dilation(M['bone'], iterations=G.n(3))
    names = ['', 'DIEA-R', 'DIEA-L', 'OTHER']
    trunk, core = big_trunks(M, R)
    src = np.zeros(M['W'].shape, np.uint8); src[core] = 3
    pedicles = {}; tube = np.zeros(M['W'].shape, bool)
    sk0 = max(ku - int(cfg.get('diea_search_above_umb_mm', 40) / dz), 0); sk1 = max(kp - int(10 / dz), sk0 + 10)
    wall = M['deep'] & (M['din'] <= cfg.get('diea_search_depth_mm', 25)) & ant & ~bd
    for si, (side, sgn) in enumerate((('right', -1), ('left', 1))):
        rect = wall & (off >= 10) & (off <= cfg.get('diea_max_offset_mm', 95)) & ((xx - xm)[None] * sgn > 0)
        Vs = np.zeros(M['W'].shape, bool)
        Vs[sk0:sk1] = apply_hysteresis_threshold(np.where(rect[sk0:sk1], M['W'][sk0:sk1], 0), 3.5, 8)
        ranks, lab = rank_components(Vs, M, R)
        if not ranks: log(f'  DIEA {side}: no candidate'); continue
        best = ranks[0]; comp = lab == best['id']
        cl = comp_centerline(comp, M['W'], R.sp)
        up = track_slices(M['EA'], M['W'], tuple(cl[0]), -1, 0, max(40.0, 0.4 * best['meanEA']))
        diea = np.concatenate([np.array(up[::-1], int).reshape(-1, 3), cl]) if up else cl
        # origin: external iliac / femoral trunk on this side, caudal end of the DIEA -> trunk by minimum cost
        cside = core.copy(); cside &= ((xx - xm)[None] * sgn > 20 / px); kb = int(diea[-1][0])
        cside[:max(kb - int(40 / dz), 0)] = False; cside[min(kb + int(70 / dz), Kn):] = False
        ends = np.argwhere(cside)
        cost = vessel_cost(M['W']); cost[~M['body'] | M['bone']] = np.inf
        pp = mcp_path(cost, R.sp, diea[-1], ends) if len(ends) else None
        if pp is None: log(f'  DIEA {side}: origin not found'); continue
        intr = trunk[tuple(pp.T)]; j1 = int(np.where(intr)[0].min()) if intr.any() else len(pp) - 1
        j1 = max(j1, 1)
        low = pp[:j1 + 1]                                       # DIEA end -> trunk entry (inclusive)
        ped = np.concatenate([low[::-1], diea[::-1][1:]])        # origin -> cranial end
        trunk_seg = pp[j1:]
        pm = np.zeros(M['W'].shape, bool); pm[tuple(ped.T)] = True
        m = ndi.binary_dilation(pm, structure=np.ones((1, 3, 3))) & (M['W'] > 2); m |= pm; src[m] = si + 1
        tube |= ndi.binary_dilation(pm, iterations=G.n(8))
        ea_p = float(M['EA'][tuple(ped.T)].mean()); el_p = float(M['EL'][tuple(ped.T)].mean()); cal = caliber(M, R, ped)
        pmm = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ped, axis=0) * np.array(R.sp), axis=1))])
        pedicles[side] = dict(path=ped.tolist(), trunk=trunk_seg.tolist(), cum=pmm.tolist(), length_mm=round(float(pmm[-1]), 1), origin_k=int(ped[0][0] + R.k0),
                              cranial_k=int(ped[-1][0] + R.k0), caliber_origin_mm=round(float(2 * np.median(cal[:10])), 1), meanEA=round(ea_p), meanEL=round(el_p),
                              AV=arterial_excess(ea_p, el_p), dominance=phase_dominance(ea_p, el_p), candidates=ranks[:4])
        log(f'  DIEA {side}: k {pedicles[side]["origin_k"]}->{pedicles[side]["cranial_k"]}, length {pedicles[side]["length_mm"]} mm, {pedicles[side]["dominance"]}')
    allowed = tube | (M['deep'] & (M['din'] <= cfg.get('wall_mm', 18)) & ant)      # rectus layer + pedicle tube (no bowel)
    band_region = np.zeros(M['W'].shape, bool)
    bk0 = max(ku - int(cfg.get('band_above_umb_mm', 60) / dz), 0); bk1 = max(kp - int(5 / dz), bk0 + 1)
    band_region[bk0:bk1] = True; band_region &= ant & (off <= cfg.get('band_max_offset_mm', 95))
    min_join = cfg.get('min_pedicle_to_junction_mm', 30)

    def accept(c):
        """Junction on the DIEA itself, at least min_join along it from the iliac origin: the first centimetres run outside the
        rectus sheath and give no cutaneous perforators. Row: medial or lateral of the DIEA trunk at the level of the exit."""
        side = 'right' if c['src'] == 'DIEA-R' else 'left' if c['src'] == 'DIEA-L' else None
        c['row'] = c['ped_join_mm'] = c['pedicle_total_mm'] = None; c['course'] = 'septocutaneous' if c['fat_frac'] >= 0.5 else 'musculocutaneous'
        if side is None: return True
        P = pedicles[side]; ped = np.array(P['path']); d = np.linalg.norm((ped - np.array(c['join'])) * np.array(R.sp), axis=1); i = int(np.argmin(d))
        if d[i] >= 4 or P['cum'][i] < min_join: return False
        c['ped_join_mm'] = round(P['cum'][i], 1); c['pedicle_total_mm'] = round(P['cum'][i] + c['len_mm'], 1)
        dk = np.abs(ped[:, 0] - c['pt'][0]); x_diea = float(ped[dk == dk.min(), 2].mean())
        c['row'] = 'medial' if abs(c['pt'][2] - xm) < abs(x_diea - xm) else 'lateral'
        return True
    perfs, st = detect_perforators(M, R, src, names, allowed, band_region, frame, dict(cfg, min_len=cfg.get('min_len', 12), max_len=cfg.get('max_len', 95), flap_srcs=FLAP_SRCS), accept)
    allp = [p for q in pedicles.values() for p in q['path']]
    if allp: qa_image(M, R, np.array(allp), perfs, FLAP_SRCS, os.path.join(cfg['_out'], 'qa', 'diep_qa.png'), [umb] + ([pub] if pub else []) + list(asis.values()))
    res = dict(R=R, M=M, info=info, frame=frame, perfs=perfs, stats=st, names=names, pedicles=pedicles,
               landmarks=dict(umbilicus=umb, umbilicus_notch_mm=umb_depth, pubis=pub, ASIS=asis, midline_x=round(xmid, 1)),
               seconds=round(time.perf_counter() - t0, 1))
    log(f'  DIEP: {len(perfs)} perforators, {res["seconds"]} s')
    return res


# ============================================================================================ main
def load_phases(root, idx, cfg, k0, k1):
    """Load the three phases on the arterial grid. The noncontrast phase is read over its whole length (landmarks); the
    contrast phases only over k0..k1. A series on another grid (thicker slices, other matrix or field of view) is resampled
    along DICOM x, y and z instead of being rejected."""
    E = {p: idx[cfg['series'][p]] for p in ('pre', 'cta', 'late')}; z = np.array([e[0] for e in E['cta']]); n = len(z)

    def place(v, a, b, fill=0):
        f = np.full((n,) + v.shape[1:], fill, np.float32); f[a:b] = v; return f
    cta, m = C.load_series(root, E['cta'], k0, k1); whole = dict(m, n=n, z_top=float(z[0])); full = dict(cta=place(cta, k0, k1)); resampled = []
    for ph in ('pre', 'late'):
        zs = np.array([e[0] for e in E[ph]]); part = ph == 'late' and len(zs) == n
        v, g = C.load_series(root, E[ph], *((k0, k1) if part else (0, len(zs)))); g.update(n=len(zs), z_top=float(zs[0]))
        if C.same_grid(g, whole): full[ph] = place(v, k0, k1) if part else v; continue
        if part: v, _ = C.load_series(root, E[ph], 0, len(zs))
        ok = np.flatnonzero((z <= zs.max() + 1.5 * g['dz']) & (z >= zs.min() - 1.5 * g['dz']))
        if not len(ok) or ok[0] > k0 or ok[-1] < k1 - 1: raise ValueError(f'series {cfg["series"][ph]} does not cover the requested slice range')
        ka, kb = int(ok[0]), int(ok[-1]) + 1
        full[ph] = place(C.resample_to_grid(v, zs, g['px'], g['org'], z[ka:kb], m['px'], m['org'], m['shape'], ph), ka, kb, -1000)
        resampled.append(ph); log(f'  {ph}: {len(zs)} slices of {g["dz"]:.2f} mm resampled onto the arterial grid ({n} slices of {m["dz"]:.2f} mm)')
    return full, m, resampled


def main(case_path, out_dir=None):
    T0 = time.perf_counter()
    cfg = C.jload(case_path); base = os.path.dirname(os.path.abspath(case_path))
    out = os.path.abspath(out_dir) if out_dir else os.path.normpath(os.path.join(base, cfg['out_dir'])); os.makedirs(out, exist_ok=True); cfg['_out'] = out
    root = os.path.normpath(os.path.join(base, cfg['dicom_root']))
    import hashlib
    idx = C.dicom_index(root, os.path.join(HERE, '_cache', 'dicom_index_' + hashlib.md5(root.lower().encode()).hexdigest()[:10] + '.json'))
    k0, k1 = cfg['k_range']
    full, meta, cfg['_resampled'] = load_phases(root, idx, cfg, k0, k1); px, dz = meta['px'], round(meta['dz'], 4)
    log(f'loaded DICOM ({time.perf_counter() - T0:.1f} s), px {px:.3f} mm, dz {dz} mm')
    import st_model
    if cfg['flap'] == 'ALT':
        xmid = midline_x(full['pre'], k0, k0 + 40)
        sides = cfg.get('sides', ['right', 'left'])
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(sides)) as ex:               # both thighs concurrently (independent crops)
            res = dict(zip(sides, ex.map(lambda s: alt_side(full, meta, cfg, s, xmid, px, dz), sides)))
        pick = max(sides, key=lambda s: (res[s]['score'], s == 'left'))
        if cfg.get('force_side'): pick = cfg['force_side']
        comp = {s: dict(score=res[s]['score'], clarity=res[s]['clarity'], perforators=len(res[s]['perfs']), lcfa_AB=sum(1 for c in res[s]['perfs'] if c['src'].startswith('LCFA') and c['grade'] in 'AB'),
                        pedicle_mm=res[s]['pedicle']['length_mm'], pedicle_dominance=res[s]['pedicle']['dominance'], seconds=res[s]['seconds']) for s in sides}
        log(f'ALT side chosen: {pick}  {comp}')
        r = res[pick]
        for s in sides:
            if s != pick: res[s]['M'] = None
        st_model.build_alt(r, comp, cfg, full, out, T0)
    else:
        r = diep_run(full, meta, cfg, px, dz)
        st_model.build_diep(r, cfg, full, out, T0)
    log(f'done in {time.perf_counter() - T0:.1f} s -> {out}')


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3): sys.exit(__doc__)
    main(*sys.argv[1:])
