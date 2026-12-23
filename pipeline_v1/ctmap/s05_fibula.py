"""Stage 5: isolate the fibula slice by slice from the seed slice, extend it to the head and malleolus, and set the
landmarks: fibular head tip (KH) and lateral malleolus tip (KL). Size limits are counts at the reference spacing."""
import numpy as np, scipy.ndimage as ndi
from flaptrace_common import jload, jdump, Grid, SIG_BONE_MM, REF_PX


def run(cfg, out):
    g = jload(f'{out}/geometry.json'); G = Grid(g['px'], g['cta']['dz']); bone = np.load(f'{out}/bone.npy'); K = bone.shape[0]
    tr = jload(f'{out}/trunks.json'); k0 = jload(f'{out}/s04_log.json')['seed_slice_k']
    # seed: the bone component nearest the peroneal trunk at k0 that is not the largest (tibia)
    bl, n = ndi.label(bone[k0]); sz = ndi.sum(bone[k0], bl, range(1, n + 1)); cs = ndi.center_of_mass(bone[k0], bl, range(1, n + 1))
    per = [q for q in tr['PER'] if q[0] == k0][0]; cand = [i for i in range(n) if i != int(np.argmax(sz))]
    if not cand: raise ValueError(f'only one bone found on the seed slice k={k0}: choose a mid-calf seed_slice_k and check crop_yx')
    i = min(cand, key=lambda i: np.hypot(cs[i][0] - per[1], cs[i][1] - per[2])); seed = cs[i]
    fib = np.zeros_like(bone)
    def trk(k, y, x, dz, kend, maxjump=8 * REF_PX / G.px, maxarea=2.2):
        prev = (y, x); parea = None
        while k != kend:
            bl, n = ndi.label(bone[k])
            if n == 0: break
            cs = ndi.center_of_mass(bone[k], bl, range(1, n + 1)); d = [np.hypot(c[0] - prev[0], c[1] - prev[1]) for c in cs]; i = int(np.argmin(d))
            a = (bl == i + 1).sum()
            if d[i] > maxjump or (parea and a > parea * maxarea and a > G.area(900)): return k
            fib[k] = bl == i + 1; prev = cs[i]; parea = max(a, G.area(200)); k += dz
        return k
    trk(k0, seed[0], seed[1], -1, -1); trk(k0 + 1, seed[0], seed[1], 1, K)
    kz = np.where(fib.any((1, 2)))[0]
    # extend to the head and malleolus on the unclosed bone threshold, where the closed mask fuses fibula and tibia/talus
    pre = np.load(f'{out}/pre.npy').astype(np.float32); body = np.load(f'{out}/body.npy')
    def ext2(k, dz, maxmiss=3, minarea=G.area(40), maxarea=G.area(1500), maxjump=12 * REF_PX / G.px):
        c = ndi.center_of_mass(fib[k]); last = k; miss = 0
        while 0 < k < K - 1 and miss <= maxmiss:
            k += dz; b = (ndi.gaussian_filter(pre[k], SIG_BONE_MM / G.px) > 180) & body[k]
            bl, n = ndi.label(b); ok = False
            if n:
                cs = ndi.center_of_mass(b, bl, range(1, n + 1)); sz = ndi.sum(b, bl, range(1, n + 1))
                c2 = [(np.hypot(q[0] - c[0], q[1] - c[1]), i) for i, q in enumerate(cs) if minarea <= sz[i] <= maxarea]
                if c2:
                    d, i = min(c2)
                    if d <= maxjump: fib[k] = bl == i + 1; c = cs[i]; last = k; miss = 0; ok = True
            if not ok: miss += 1
        return last
    top = ext2(int(kz.min()), -1, maxmiss=G.k(6)); bot = ext2(int(kz.max()), 1, maxmiss=G.k(50))
    # fill slices where the fibula touched another bone: closed-mask bone within 10 px of the interpolated centroid
    kk = np.where(fib.any((1, 2)))[0]; cen = {k: ndi.center_of_mass(fib[k]) for k in kk}
    yy, xx = np.mgrid[:bone.shape[1], :bone.shape[2]]; filled = []
    for k in range(int(kk.min()), int(kk.max()) + 1):
        if k in cen: continue
        a = kk[kk < k].max(); b = kk[kk > k].min(); t = (k - a) / (b - a)
        cy = cen[a][0] * (1 - t) + cen[b][0] * t; cx = cen[a][1] * (1 - t) + cen[b][1] * t
        fib[k] = bone[k] & ((yy - cy) ** 2 + (xx - cx) ** 2 <= G.area(100)); filled.append(k)
    kz = np.where(fib.any((1, 2)))[0]
    np.save(f'{out}/fib.npy', fib)
    log = dict(tracked_k=[int(kz.min()), int(kz.max())], KH=int(kz.min()), KL=int(kz.max()), stop_top=int(top), stop_bot=int(bot), filled_slices=len(filled))
    jdump(log, f'{out}/s05_log.json', indent=1); return log
