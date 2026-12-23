"""Stage 6: perforator candidates. Vessels that cross the deep fascia are traced back to a source trunk by a minimum-cost
path through the vessel score W, graded for continuity, and given skin coordinates. Output: perfs.json, perforator_table.csv."""
import csv, collections, numpy as np, scipy.ndimage as ndi
from skimage.graph import MCP_Geometric
from skimage import measure
from flaptrace_common import jload, jdump, Grid, path_cost, path_gap, fascial_exits, GAP_A_MM, GAP_B_MM, W_VESSEL, BAND_MM, EXIT_EA_MIN
NAMES = ['', 'POP', 'ATA', 'PTA', 'PER', 'GSV', 'SSV']


def grade(c):
    """Continuity grade. frac: share of path voxels with W > 3. gap_mm: longest weak stretch, true 3D millimetres.
    endEA: enhancement of the last voxels before the fascia (HU). approach_mm: how far the path rises towards the fascia."""
    if c['frac'] >= 0.85 and c['gap_mm'] <= GAP_A_MM and c['endEA'] >= 40 and c['approach_mm'] >= 1.5: return 'A'
    if c['frac'] >= 0.7 and c['gap_mm'] <= GAP_B_MM and c['endEA'] >= 15: return 'B'
    if c['frac'] >= 0.6 and c['gap_mm'] <= 12: return 'C'


def run(cfg, out):
    g = jload(f'{out}/geometry.json'); px = g['px']; dz = round(g['cta']['dz'], 3); sp = (dz, px, px); G = Grid(px, dz)
    W = np.load(f'{out}/W.npy'); EA = np.load(f'{out}/EA.npy'); body = np.load(f'{out}/body.npy'); bone = np.load(f'{out}/bone.npy')
    deep = np.load(f'{out}/deep.npy'); fib = np.load(f'{out}/fib.npy'); tr = jload(f'{out}/trunks.json')
    l4 = jload(f'{out}/s04_log.json'); l5 = jload(f'{out}/s05_log.json')
    KH, KL = l5['KH'], l5['KL']; kA, kP = l4['k_ATA_split'], l4['k_PER_split']; K = W.shape[0]
    D = {n: {q[0]: (q[1], q[2]) for q in p} for n, p in tr.items()}
    # source labels along each trunk centreline: above the branching levels the trunk is popliteal / tibioperoneal (POP)
    src = np.zeros(W.shape, np.uint8); kfirst = min(kA, kP)
    for n in ('ATA', 'PTA', 'PER'):
        for k, (y, x) in D[n].items():
            if k < kfirst or (n == 'ATA' and k < kA) or (n in ('PTA', 'PER') and k < kP): src[k, y, x] = 1
            else: src[k, y, x] = NAMES.index(n)
    for n in ('GSV', 'SSV'):
        for k, (y, x) in D[n].items(): src[k, y, x] = NAMES.index(n)
    K0, K1 = max(KH + int(round(4.8 / dz)), 0), min(KL - int(round(32.8 / dz)), K)  # physical mm search window (4.8 mm below FH to 32.8 mm above malleolus)
    skin_in = ndi.binary_erosion(body, structure=np.ones((1, 3, 3)), iterations=G.n(2))
    deep_d = ndi.binary_dilation(deep, structure=np.ones((1, 3, 3))) & skin_in
    supv = np.zeros(W.shape, bool)
    for n in ('GSV', 'SSV'):
        for k, y, x, _ in tr[n]: supv[k, y, x] = True
    supv = ndi.binary_dilation(supv, structure=np.ones((1, 3, 3)), iterations=G.n(4))
    cost = path_cost(W)
    cost[~deep_d | bone | supv] = np.inf; pad = G.k(25); cost[:max(K0 - pad, 0)] = np.inf; cost[K1 + pad:] = np.inf
    m1 = MCP_Geometric(cost, sampling=sp, fully_connected=True)
    c1, _ = m1.find_costs([tuple(i) for i in np.argwhere((src >= 1) & (src <= 4) & deep_d & ~supv)])
    din = ndi.distance_transform_edt(deep, sampling=sp); dout = ndi.distance_transform_edt(~deep, sampling=sp)
    band = deep_d & (din <= BAND_MM) & (W > W_VESSEL) & (EA >= EXIT_EA_MIN) & np.isfinite(c1) & ~supv
    band &= ndi.distance_transform_edt(~((src >= 1) & (src <= 4)), sampling=sp) >= 8                        # shortest path graded below; a trunk lying under the fascia is not an exit
    band[:K0] = False; band[K1:] = False
    Vout = (W > W_VESSEL) & skin_in & ~bone & ~deep; lo, no = ndi.label(Vout, structure=np.ones((3, 3, 3)))
    osz = ndi.sum(Vout, lo, range(1, no + 1)); omax = ndi.maximum(dout, lo, range(1, no + 1))
    raw = []
    for p in fascial_exits(band, c1, W, sp):
        path = np.array(m1.traceback(p)); w = W[path[:, 0], path[:, 1], path[:, 2]]
        seg, gap_mx = path_gap(path, w, sp); L = float(seg.sum())
        if L < 6: continue
        cum = np.concatenate([[0], np.cumsum(seg)]); j = np.searchsorted(cum, L - 10)
        approach = float(din[tuple(path[max(j, 0)])] - din[p])
        n3 = G.n(3); nb26 = lo[max(p[0] - 2, 0):p[0] + 3, max(p[1] - n3, 0):p[1] + n3 + 1, max(p[2] - n3, 0):p[2] + n3 + 1]; ids = np.unique(nb26[nb26 > 0])
        oc = max([(osz[q - 1], omax[q - 1]) for q in ids], default=(0, 0)); s0 = tuple(path[0])
        raw.append(dict(pt=list(p), src=NAMES[src[s0]], join_k=int(s0[0]), len_mm=round(L, 1), frac=round(float((w > 3).mean()), 2), gap_mm=round(gap_mx, 1),
                        meanEA=int(EA[path[:, 0], path[:, 1], path[:, 2]].mean()), endEA=int(EA[path[-8:, 0], path[-8:, 1], path[-8:, 2]].mean()),
                        approach_mm=round(approach, 1), out_vox=int(oc[0]), dist_fh_mm=round((p[0] - KH) * dz, 1), path=path.tolist()))
    L_ = []
    fib_mm = (KL - KH) * dz
    for c in raw:
        if not (10 <= c['dist_fh_mm'] <= fib_mm - 36) or not (8 <= c['len_mm'] <= 130): continue
        gr = grade(c)
        if gr: c['grade'] = gr; c['score'] = 'ABC'.index(gr) * 10 - c['frac'] * 3 + c['gap_mm'] * 0.2 - min(c['endEA'], 150) / 100; L_.append(c)
    L_.sort(key=lambda c: c['score']); keep = []
    for c in L_:
        q = np.array(c['pt']) * [dz, px, px]
        if any(np.linalg.norm(q - np.array(r['pt']) * [dz, px, px]) < 11 for r in keep): continue
        keep.append(c)
    keep.sort(key=lambda c: c['dist_fh_mm'])
    # skin coordinates: arc length along the skin contour from the fibula line (centre->fibula direction, smoothed)
    KA, KB = max(KH - G.k(60), 0), min(KL + G.k(26), K)
    fk = np.where(fib.any((1, 2)))[0]
    C = np.array([ndi.center_of_mass(body[k]) for k in range(KA, KB)])
    F = np.array([ndi.center_of_mass(fib[min(max(k, fk.min()), fk.max())]) for k in range(KA, KB)])
    r = F - C; r /= np.linalg.norm(r, axis=1, keepdims=True); r = ndi.gaussian_filter1d(r, G.kf(12), axis=0, mode='nearest'); r /= np.linalg.norm(r, axis=1, keepdims=True)
    C = ndi.gaussian_filter1d(C, G.kf(6), axis=0, mode='nearest'); cont = {}
    def contour(k):
        if k not in cont:
            cc = max(measure.find_contours(body[k].astype(float), 0.5), key=len)
            area = 0.5 * np.sum(cc[:-1, 1] * cc[1:, 0] - cc[1:, 1] * cc[:-1, 0])
            if area < 0: cc = cc[::-1]
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(cc, axis=0).T) * px)])
            d = cc - C[k - KA]; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; i0 = int(np.argmax(d @ r[k - KA])); cont[k] = (cc, s, i0)
        return cont[k]
    k_mid = (KH + KL) // 2; cc, s, i0 = contour(k_mid); j = np.argmin(np.abs(s - ((s[i0] + 8) % s[-1]))); SIGN = 1 if cc[j, 0] > cc[i0, 0] else -1
    def arc(k, ys, xs):
        k = int(min(max(k, KA), KB - 1)); cc, s, i0 = contour(k); L = s[-1]
        i1 = ((cc[None, :, 0] - np.atleast_1d(ys)[:, None]) ** 2 + (cc[None, :, 1] - np.atleast_1d(xs)[:, None]) ** 2).argmin(1)
        return ((s[i1] - s[i0] + L / 2) % L - L / 2) * SIGN, i1, cc
    for i, c in enumerate(keep):
        c['id'] = i + 1; k, y, x = c['pt']; d, i1, cc = arc(k, [y], [x])
        c['off_post_mm'] = round(float(d[0]), 1); c['skin_yx'] = [float(cc[i1[0], 0]), float(cc[i1[0], 1])]
        c['depth_mm'] = round(float(np.hypot(cc[i1[0], 0] - y, cc[i1[0], 1] - x) * px), 1); c['join_fh_cm'] = round((c['join_k'] - KH) * dz / 10, 1)
    lat = [float(r[len(r) // 2][1]), float(r[len(r) // 2][0])]                        # lateral direction (x, y): centre of the leg to the fibula
    jdump(dict(perfs=keep, KH=KH, KL=KL, KA=KA, KB=KB, SIGN=SIGN, dz=dz, px=px, lateral_xy=lat), f'{out}/perfs.json')
    with open(f'{out}/perforator_table.csv', 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh); wr.writerow(['id', 'bundle', 'grade', 'dist_from_fibular_head_cm', 'offset_from_fibula_line_mm(+posterior)', 'depth_fascia_to_skin_mm',
                                          'origin_level_cm_from_FH', 'subfascial_path_mm', 'vessel_fraction', 'max_gap_mm', 'mean_enhancement_HU', 'k_index', 'y', 'x'])
        for c in keep: wr.writerow([c['id'], c['src'], c['grade'], round(c['dist_fh_mm'] / 10, 1), c['off_post_mm'], c['depth_mm'], c['join_fh_cm'], c['len_mm'], c['frac'], c['gap_mm'], c['meanEA'], *c['pt']])
    log = dict(raw=len(raw), graded=len(L_), kept=len(keep), by_src_grade={f'{a}{b}': n for (a, b), n in collections.Counter((c['src'], c['grade']) for c in keep).items()})
    jdump(log, f'{out}/s06_log.json', indent=1); return log
