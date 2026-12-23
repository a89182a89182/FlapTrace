"""Stage 4: follow the source trunks (ATA, PTA, peroneal) and superficial veins (GSV, SSV) up and down from one seed per
vessel on a mid-calf slice, and find the branching levels.

Case file: `seed_slice_k` is the slice, counted cranial first within the cropped volume, on which the seeds were read
(default 300). `trunk_seeds` holds one [y, x] per vessel inside the crop box; `trunk_seeds_k300` is accepted as well."""
import numpy as np, scipy.ndimage as ndi
from flaptrace_common import jload, jdump, Grid


def run(cfg, out):
    g = jload(f'{out}/geometry.json'); G = Grid(g['px'], g['cta']['dz'])
    EA = np.load(f'{out}/EA.npy'); bone = np.load(f'{out}/bone.npy'); body = np.load(f'{out}/body.npy')
    s = EA.copy(); s[ndi.binary_dilation(bone, structure=G.box(1)) | ~body] = -200
    K = s.shape[0]; ks = int(cfg.get('seed_slice_k', 300)); seeds = cfg.get('trunk_seeds') or cfg['trunk_seeds_k300']
    if not 0 <= ks < K: raise ValueError(f'seed_slice_k {ks} is outside the cropped volume (0 to {K - 1})')

    def window(k, y, x, r):
        w = s[k, max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]; i = np.unravel_index(np.argmax(w), w.shape)
        return max(y - r, 0) + int(i[0]), max(x - r, 0) + int(i[1]), float(w[i])

    def track(k, y, x, dz, kend, r=G.n(2), thr=60):
        y, x, v = window(k, y, x, G.n(3)); p = [(k, y, x, v)]
        while k != kend:
            if not (r <= y < s.shape[1] - r and r <= x < s.shape[2] - r): break      # stop at the crop edge
            k += dz; y1, x1, v = window(k, y, x, r)
            if v < thr: break
            y, x = y1, x1; p.append((k, y, x, v))
        return p
    tr = {}
    for n, (y, x) in seeds.items():
        up = track(ks, y, x, -1, 0); dn = track(ks, y, x, 1, K - 1); tr[n] = up[::-1] + dn[1:]
    jdump(tr, f'{out}/trunks.json')
    D = {n: {q[0]: (q[1], q[2]) for q in p} for n, p in tr.items()}

    def split(a, b, thr_mm=2.7):
        for k in sorted(D[a]):
            if k in D[b] and np.hypot(D[a][k][0] - D[b][k][0], D[a][k][1] - D[b][k][1]) * G.px > thr_mm: return k
        raise ValueError(f'{a} and {b} never separate: check that the seeds lie on two different vessels')
    log = dict(seed_slice_k=ks, extent={n: [p[0][0], p[-1][0]] for n, p in tr.items()}, k_ATA_split=split('ATA', 'PTA'), k_PER_split=split('PER', 'PTA'))
    jdump(log, f'{out}/s04_log.json', indent=1); return log
