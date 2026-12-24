"""Automatic start points for the five vessels, from fixed anatomical rules on a mid-calf slice. No AI model.

Frame on one slice: origin = tibia centre, u = towards the fibula (mm), v = backwards, at right angles to u (mm).
  anterior tibial  : between the bones, in front of or on the tibia-fibula line
  peroneal         : just behind the fibula
  posterior tibial : behind the tibia, on the inner side of the peroneal artery
The rules are applied on several slices. The start is accepted only if arteries followed from different slices coincide and
if they join near the knee in the anatomical order. Otherwise the leg is refused instead of being analysed wrongly."""
import itertools, json, numpy as np, scipy.ndimage as ndi
from skimage.registration import phase_cross_correlation
from flaptrace_common import jload, jdump, Grid, SIG_BONE_MM
from auto_setup import SetupError

ART = ('ATA', 'PTA', 'PER')
CENTRE = dict(ATA=(0.58, -6.0), PTA=(0.42, 17.0), PER=(-10.0, 12.0)); SPREAD = dict(ATA=(0.12, 5.0), PTA=(0.14, 6.0), PER=(6.0, 4.5))
FRACTIONS = (0.43, 0.36, 0.50, 0.29, 0.57)
VEIN_ANGLE = dict(GSV=(-20, 60), SSV=(95, 155)); VEIN_MIN_HU = 60       # degrees around the leg centre; a weaker spot is not called a vein


def motion(out, log):
    """Leg movement between the phases: in-plane shift per level. Applied only if it varies by more than 1 mm along the leg."""
    g = jload(f'{out}/geometry.json'); px, dz = g['px'], g['cta']['dz']; pre = np.load(f'{out}/pre.npy', mmap_mode='r'); K = pre.shape[0]; h = max(2, int(round(5 / dz)))
    ks = np.arange(h, K - h, max(1, int(round(10 / dz)))); clip = lambda a: np.clip(np.asarray(a, np.float32), 100, 700).mean(0); log['motion_mm'] = {}
    for nm in ('cta', 'late'):
        v = np.load(f'{out}/{nm}.npy'); s = []
        for k in ks: s.append(phase_cross_correlation(clip(pre[k - h:k + h + 1]), clip(v[k - h:k + h + 1]), upsample_factor=10)[0])
        s = ndi.median_filter(np.array(s), size=(5, 1), mode='nearest'); rng = float((np.percentile(s, 95, 0) - np.percentile(s, 5, 0)).max() * px); used = 1.0 < rng < 25
        log['motion_mm'][nm] = dict(range=round(rng, 1), max=round(float(np.abs(s).max() * px), 1), corrected=used)
        if used:
            s = ndi.gaussian_filter1d(s, 1, axis=0, mode='nearest'); sy, sx = (np.interp(np.arange(K), ks, s[:, i]) for i in (0, 1))
            for k in range(K): v[k] = np.rint(ndi.shift(v[k].astype(np.float32), (sy[k], sx[k]), order=1, mode='nearest'))
            np.save(f'{out}/{nm}.npy', v)


NOISE_MAX_HU = 15.0                                # muscle noise after subtraction. Usable scans measured 7 to 10; at 22 false perforators appeared


def quality(out, log):
    sd = jload(f'{out}/s02_log.json')['EA_muscle_robust_sd']; log['noise_HU'] = round(sd, 1)
    if sd > NOISE_MAX_HU: raise SetupError(f'Too much image noise (muscle noise {sd:.0f} HU, limit {NOISE_MAX_HU:.0f}), or the leg moved between scans. Such images give false perforators, so the program stopped without a result.')


def find(cfg, out, log):
    g = jload(f'{out}/geometry.json'); px, dz = g['px'], g['cta']['dz']; G = Grid(px, dz); leg = cfg['leg']
    EA = np.load(f'{out}/EA.npy', mmap_mode='r'); EL = np.load(f'{out}/EL.npy', mmap_mode='r'); bone = np.load(f'{out}/bone.npy'); body = np.load(f'{out}/body.npy'); K = EA.shape[0]
    s = np.array(EA); s[ndi.binary_dilation(bone, structure=G.box(1)) | ~body] = -200
    r0, r1 = (q - leg['i0'] for q in leg['run_idx']); h = int(round(4 / dz))

    def window(k, y, x, r):
        w = s[k, max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]; i = np.unravel_index(np.argmax(w), w.shape); return max(y - r, 0) + int(i[0]), max(x - r, 0) + int(i[1]), float(w[i])

    def track(ks, y, x):                                                                    # same rule as s04_trunks
        y0, x0, v = window(ks, y, x, G.n(3)); d = {ks: (y0, x0)}
        for step, end in ((-1, 0), (1, K - 1)):
            k, y, x = ks, y0, x0
            while k != end and G.n(2) <= y < s.shape[1] - G.n(2) and G.n(2) <= x < s.shape[2] - G.n(2):
                k += step; y1, x1, v = window(k, y, x, G.n(2))
                if v < 60: break
                y, x = y1, x1; d[k] = (y, x)
        return d

    def frame(k):
        b = bone[k - h:k + h + 1].mean(0) > .5; lb, n = ndi.label(b)
        if n < 2: return None
        ar = ndi.sum(b, lb, range(1, n + 1)) * px * px; cs = np.array(ndi.center_of_mass(b, lb, range(1, n + 1))); t = int(np.argmax(ar)); T = cs[t]
        sg = 1 if cfg['side'] == 'left' else -1
        c = [i for i in range(n) if i != t and 50 <= ar[i] <= 450 and 25 <= np.hypot(*(cs[i] - T)) * px <= 65 and (cs[i][1] - T[1]) * sg > 0]
        if not c: return None
        F = cs[max(c, key=lambda i: ar[i])]; u = (F - T) * px; d = float(np.hypot(*u)); u = u / d; v = np.array([u[1], -u[0]]); v = v if v[0] > 0 else -v
        return T, F, d, u, v

    def solve(k):
        fr = frame(k)
        if fr is None: return None
        T, F, d, u, v = fr; m = ndi.gaussian_filter(np.where(s[k] <= -200, 0, np.asarray(s[k - h:k + h + 1]).clip(-50, 600).mean(0)), .5 / px)
        pk = np.argwhere((m == ndi.maximum_filter(m, size=2 * int(round(2 / px)) + 1)) & (m > 30)); C = {n: [] for n in ART}
        for p in pk:
            a = float(np.dot((p - T) * px, u)); b = float(np.dot((p - T) * px, v))
            for n in ART:
                x = a - d if n == 'PER' else a / d; e = ((x - CENTRE[n][0]) / SPREAD[n][0]) ** 2 + ((b - CENTRE[n][1]) / SPREAD[n][1]) ** 2
                if e < 9: C[n].append((e, float(m[tuple(p)]), a, b, tuple(int(q) for q in p)))
        if not all(C.values()): return None
        for n in ART:                                                                       # an artery runs on for centimetres; noise and muscle branches do not
            L = []
            for e, i, a, b, p in C[n]:
                t = track(k, *p); up, dn = (k - min(t)) * dz, (max(t) - k) * dz; run = min(up, 60) + min(dn, 60)
                if run >= 30: L.append((2.5 * min(i, 200) / 200 + 2.5 * run / 120 - 0.35 * e, a, b, p, t))
            C[n] = sorted(L, key=lambda q: -q[0])[:6]
        best = None
        for A, P, R in itertools.product(*(C[n] for n in ART)):
            if not (A[2] < R[2] - 5 and A[2] < P[2] - 6 and P[1] < R[1] - 5): continue       # order: ATA in front, PTA inside, PER outside
            sc = A[0] + P[0] + R[0]
            if best is None or sc > best[0]: best = (sc, dict(ATA=A, PTA=P, PER=R))
        return best and (best[0], best[1], fr)
    sol = {}
    for f in FRACTIONS:
        k = int(np.clip(round(r0 + f * (r1 - r0)), h, K - h - 1)); q = solve(k)
        if q: sol[k] = q
    if len(sol) < 2: raise SetupError('The three main calf arteries are not clearly visible (poor enhancement, metal, or leg movement between scans).')

    def agree(a, b):                                                                        # artery n followed from slice a passes the one chosen on slice b
        o = {}
        for n in ART:
            t = sol[a][1][n][4]; p = sol[b][1][n][3]; o[n] = b in t and np.hypot(t[b][0] - p[0], t[b][1] - p[1]) * px <= 3.5
        return o
    vote = {a: sum(all(agree(a, b).values()) for b in sol if b != a) for a in sol}; kb = max(sol, key=lambda a: (vote[a], sol[a][0])); B = sol[kb][1]
    log['levels'] = {str(k): dict(score=round(q[0], 2), votes=vote[k], **{n: [round(q[1][n][1], 1), round(q[1][n][2], 1)] for n in ART}) for k, q in sorted(sol.items())}

    def meet(a, b):                                                                         # most distal level at which two arteries are one vessel
        ta, tb = B[a][4], B[b][4]; k = [q for q in ta if q in tb and q <= kb and np.hypot(ta[q][0] - tb[q][0], ta[q][1] - tb[q][1]) * px <= 2.7]; return max(k, default=None)
    J = dict(ATA_PTA=meet('ATA', 'PTA'), PER_PTA=meet('PER', 'PTA'), PER_ATA=meet('PER', 'ATA')); log['joins_k'] = J
    order = J['PER_PTA'] is not None and (J['ATA_PTA'] is None or J['PER_PTA'] >= J['ATA_PTA']) and (J['PER_ATA'] is None or J['PER_PTA'] >= J['PER_ATA'])
    log['checks'] = dict(levels_solved=len(sol), levels_agreeing=vote[kb] + 1, joins_in_order=bool(order), ATA_joins=J['ATA_PTA'] is not None)
    if vote[kb] < 1: raise SetupError('The arteries found at different levels do not match, so the peroneal artery cannot be identified. The program stopped without a result.')
    if not order: raise SetupError('The peroneal artery does not join the posterior tibial artery proximally (unusual anatomy or interrupted images). The program stopped without a result.')
    if J['ATA_PTA'] is None: raise SetupError('The anterior tibial artery does not join the main vessel below the knee (possible occlusion, interrupted images, or knee not scanned). The program stopped without a result.')
    # superficial veins (only used to keep them out of the search): best enhancing spot of either phase just under the skin, looked for by
    # direction from the centre of the leg (0 = inner side, 90 = back, 180 = outer side), away from bone edges, where misalignment looks like contrast
    T, F, d, u, v = sol[kb][2]; yy, xx = np.mgrid[:s.shape[1], :s.shape[2]]; C0 = ndi.center_of_mass(body[kb]); cu = (yy - C0[0]) * u[0] + (xx - C0[1]) * u[1]; cv = (yy - C0[0]) * v[0] + (xx - C0[1]) * v[1]
    ang = np.degrees(np.arctan2(cv, -cu)); ds = ndi.distance_transform_edt(np.pad(body[kb], 1))[1:-1, 1:-1] * px; db = ndi.distance_transform_edt(~bone[kb - h:kb + h + 1].any(0)) * px; near = (ds > 2.5) & (ds < 14) & (db > 3)
    mA = ndi.gaussian_filter(np.asarray(EA[kb - h:kb + h + 1]).mean(0), .5 / px); mL = ndi.gaussian_filter(np.asarray(EL[kb - h:kb + h + 1]).mean(0), .5 / px)
    seeds = {n: [int(q) for q in B[n][3]] for n in ART}; log['veins'] = {}; log['veins_unclear'] = []
    for n, (a0, a1) in VEIN_ANGLE.items():
        z = near & (ang > a0) & (ang < a1); z = z if z.any() else near; f = np.where(z, 2 * mA + mL, -1e9); p = np.unravel_index(np.argmax(f), f.shape); seeds[n] = [int(p[0]), int(p[1])]; log['veins'][n] = [round(float(mA[p])), round(float(mL[p]))]
        if max(mA[p], mL[p]) < VEIN_MIN_HU: log['veins_unclear'].append(n)
    cfg['seed_slice_k'] = int(kb); cfg['trunk_seeds'] = seeds; log['seed_slice_k'] = int(kb); log['trunk_seeds'] = seeds; return seeds


def drop_unclear(out, cfg, log):
    """A vein without visible contrast must not block the search along a line of noise: keep its start point only."""
    if log['veins_unclear']:
        t = jload(f'{out}/trunks.json')
        for n in log['veins_unclear']: t[n] = [q for q in t[n] if q[0] == cfg['seed_slice_k']]
        jdump(t, f'{out}/trunks.json')


def head(out, log):
    """Plain scan with thick slices: its fibular head melts into the tibia, so the tip would be set too low. Follow the head upwards on the
    thin arterial scan instead, slice by slice, as long as a separate bone piece of the right size lies on top of the previous one."""
    g = jload(f'{out}/geometry.json'); px, dz = g['px'], g['cta']['dz']; src = g['pre'].get('resampled_from') or g['pre']; L5 = jload(f'{out}/s05_log.json')
    if src['dz'] <= 2: return L5
    G = Grid(px, dz); fib = np.load(f'{out}/fib.npy'); cta = np.load(f'{out}/cta_reg.npy', mmap_mode='r'); top = L5['KH']; k = min(top + int(round(8 / dz)), L5['KL']); c = np.array(ndi.center_of_mass(fib[k])); last = k; add = {}
    while k > 0 and last - k <= 4 / dz and (top - k) * dz < 40:
        k -= 1; im = ndi.gaussian_filter(np.asarray(cta[k], np.float32), SIG_BONE_MM / px); best = None
        for th in (160, 200, 250):
            b = ndi.binary_fill_holes(ndi.binary_opening(im > th, structure=np.ones((3, 3)), iterations=G.n(1))); lb, n = ndi.label(b)
            for i in range(1, n + 1) if n else ():
                m = lb == i; a = m.sum() * px * px
                if 15 <= a <= 650:
                    q = np.array(ndi.center_of_mass(m)); j = np.hypot(*(q - c)) * px
                    if j <= 5 and (best is None or a > best[0]): best = (a, q, m)
        if best: c = 0.5 * c + 0.5 * best[1]; last = k; add[k] = best[2]
    if last < top:
        for q in range(last, top):
            if not fib[q].any(): fib[q] = add[q] if q in add else add[min(add, key=lambda i: abs(i - q))]           # no empty slice inside the bone
        np.save(f'{out}/fib.npy', fib); log['fibular_head_raised_mm'] = round((top - last) * dz, 1); L5['KH_plain_scan'] = top; L5['KH'] = int(last); jdump(L5, f'{out}/s05_log.json', indent=1)
    return L5


def picture(out, cfg, unclear=()):
    """One axial slice with the vessels labelled, for the doctor to glance at."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    k = cfg['seed_slice_k']; im = np.load(f'{out}/cta_reg.npy', mmap_mode='r')[k]; fig, ax = plt.subplots(figsize=(6, 6 * im.shape[0] / im.shape[1]), dpi=130); ax.imshow(np.asarray(im), cmap='gray', vmin=-100, vmax=350)
    for n, c in (('ATA', '#b18cff'), ('PTA', '#35e0a8'), ('PER', '#ffb04a'), ('GSV', '#7ab8ff'), ('SSV', '#7ab8ff')):
        if n in unclear: continue
        y, x = cfg['trunk_seeds'][n]; ax.plot(x, y, 'o', ms=13, mfc='none', mec=c, mew=1.6); ax.annotate(n, (x, y), xytext=(9, 7), textcoords='offset points', color=c, fontsize=10, weight='bold')
    ax.axis('off'); fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f'{out}/auto_check.png'); plt.close(fig)
