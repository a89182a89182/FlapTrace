"""Stage 8: 3D model data for the planner page: surface meshes (skin with unrolled u, v coordinates, muscle compartment,
tibia and foot/knee bones, fibula, vessel territories), perforator paths, trunk centrelines, and the axial CTA slices along
every candidate. Each slice is stored once, in sheets shared by all candidates. The sheets come from the registered arterial phase (cta_reg.npy), that is, the same
coordinate frame as the traced paths; grey levels are unfiltered CT numbers. Output: data.json."""
import base64, io, numpy as np, scipy.ndimage as ndi
from skimage import measure
import fast_simplification as fs
from PIL import Image
from flaptrace_common import __version__, jload, jdump, Grid


def enc(a): return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
def run(cfg, out):
    g = jload(f'{out}/geometry.json'); px = g['px']; dz = round(g['cta']['dz'], 3); G = Grid(px, dz)
    l4 = jload(f'{out}/s04_log.json'); l5 = jload(f'{out}/s05_log.json'); PJ = jload(f'{out}/perfs.json')
    KH, KL = l5['KH'], l5['KL']; kA, kP = l4['k_ATA_split'], l4['k_PER_split']; KA, KB = PJ['KA'], PJ['KB']; SIGN = PJ['SIGN']
    body = np.load(f'{out}/body.npy'); deep = np.load(f'{out}/deep.npy'); bone = np.load(f'{out}/bone.npy'); fib = np.load(f'{out}/fib.npy'); terr = np.load(f'{out}/terr.npy')
    K = body.shape[0]; y0c, y1c, x0c, x1c = g['crop_yx']
    def xyz(k, y, x): return np.stack([x * px, y * px, -k * dz], 1).astype(np.float32)
    def mesh(mask, step, sig, target, k0):
        m = ndi.gaussian_filter(mask.astype(np.float32), sig)
        if step > 1: m = m[::step, ::step, ::step]
        if m.max() <= 0.5: return np.zeros((3, 3), np.float32), np.array([[0, 1, 2]], np.uint32)      # nothing to show: one empty triangle
        v, f, _, _ = measure.marching_cubes(np.pad(m, 1), 0.5); v = (v - 1) * step; v[:, 0] += k0
        if target and len(f) > target: v, f = fs.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - target / len(f))
        return xyz(v[:, 0], v[:, 1], v[:, 2]), f.astype(np.uint32)
    def pack(v, f, **kw): return dict(v=enc(v), f=enc(f), nv=len(v), nf=len(f), **{k: enc(a) for k, a in kw.items()})
    M = {}; tk0 = max(KH - G.k(26), 0)
    sv, sf = mesh(body[KA:KB], 2, 1.2, 60000, KA)
    M['muscle'] = pack(*mesh(deep[KA:KB], 2, 1.2, 50000, KA))
    M['fibula'] = pack(*mesh(fib[KA:KB], 1, 1.0, 30000, KA))
    for i, n in ((1, 'v_pop'), (2, 'v_ata'), (3, 'v_pta'), (4, 'v_per'), (5, 'v_other')):
        M[n] = pack(*mesh((terr == i)[tk0:KB], 1, 0.6, 60000 if i == 5 else 40000, tk0))
    # whole-leg low-resolution noncontrast: tibia, knee and foot bones, and skin outside the main mesh for context
    lo = np.load(f'{out}/pre_lowres.npy').astype(np.float32); N = lo.shape[0]; L_ = g['lowres']
    dlo = (L_['z_top'] - L_['z_bot']) / (N - 1); kofn = (g['pre']['z_top'] - (L_['z_top'] - np.arange(N) * dlo)) / dz
    def lmesh(mask, sig, target):
        m = ndi.gaussian_filter(mask.astype(np.float32), sig)
        if m.max() <= 0.5: return np.zeros((3, 3), np.float32), np.array([[0, 1, 2]], np.uint32)
        v, f, _, _ = measure.marching_cubes(np.pad(m, 1), 0.5); v -= 1
        if len(f) > target: v, f = fs.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - target / len(f))
        k = np.interp(v[:, 0], np.arange(N), kofn); return xyz(k, 2 * v[:, 1] - y0c, 2 * v[:, 2] - x0c), f.astype(np.uint32)
    yb0, yb1, xb0, xb1 = y0c / 2, y1c / 2 + 3, x0c / 2 - 3, x1c / 2 + 3      # crop box in low-res pixels (this leg only)
    lbody = lo > -300; lbody[:, :, int(xb1):] = False; lbody[:, :, :max(int(xb0), 0)] = False
    lbody = ndi.binary_opening(lbody, structure=np.ones((1, 5, 5))); lab, nl = ndi.label(lbody); sz = ndi.sum(lbody, lab, range(1, nl + 1)); lbody = lab == (1 + np.argmax(sz))
    for n in range(N): lbody[n] = ndi.binary_fill_holes(lbody[n])
    lb = ndi.binary_closing((ndi.gaussian_filter(lo, 0.6) > 230) & lbody, structure=np.ones((3, 3, 3)))
    for n in range(N): lb[n] = ndi.binary_fill_holes(lb[n])
    lab, nl = ndi.label(lb); sz = ndi.sum(lb, lab, range(1, nl + 1)); com = ndi.center_of_mass(lb, lab, range(1, nl + 1))
    lb = np.isin(lab, [i + 1 for i in range(nl) if sz[i] > G.area(150) and xb0 <= com[i][2] < xb1 and com[i][1] < yb1])
    fl = np.zeros(lb.shape, bool); ks, ys, xs = np.where(fib); nn = np.clip(np.round(np.interp(ks, kofn, np.arange(N))).astype(int), 0, N - 1)
    yl, xl = (ys + y0c) // 2, (xs + x0c) // 2; ok = (yl < lb.shape[1]) & (xl < lb.shape[2]); fl[nn[ok], yl[ok], xl[ok]] = True
    M['bone'] = pack(*lmesh(lb & ~ndi.binary_dilation(fl, iterations=1), 0.8, 70000))
    lbody[(kofn >= KA + 4) & (kofn <= KB - 4)] = False; M['skin_ctx'] = pack(*lmesh(lbody, 1.0, 30000))
    # skin u (mm below fibular head) and v (mm along skin from the fibula line, + posterior), as in stage 6
    fk = np.where(fib.any((1, 2)))[0]; C = np.array([ndi.center_of_mass(body[k]) for k in range(KA, KB)])
    F = np.array([ndi.center_of_mass(fib[min(max(k, fk.min()), fk.max())]) for k in range(KA, KB)])
    r = F - C; r /= np.linalg.norm(r, axis=1, keepdims=True); r = ndi.gaussian_filter1d(r, G.kf(12), axis=0, mode='nearest'); r /= np.linalg.norm(r, axis=1, keepdims=True)
    C = ndi.gaussian_filter1d(C, G.kf(6), axis=0, mode='nearest'); cont = {}
    def contour(k):
        if k not in cont:
            cc = max(measure.find_contours(body[k].astype(float), 0.5), key=len)
            if 0.5 * np.sum(cc[:-1, 1] * cc[1:, 0] - cc[1:, 1] * cc[:-1, 0]) < 0: cc = cc[::-1]
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(cc, axis=0).T) * px)])
            d = cc - C[k - KA]; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; cont[k] = (cc, s, int(np.argmax(d @ r[k - KA])))
        return cont[k]
    vk, vy, vx = -sv[:, 2] / dz, sv[:, 1] / px, sv[:, 0] / px; uv = np.zeros((len(sv), 2), np.float32); kk = np.clip(np.round(vk).astype(int), KA, KB - 1)
    for k in np.unique(kk):
        idx = np.where(kk == k)[0]; cc, s, i0 = contour(k); L = s[-1]
        i1 = ((cc[None, :, 0] - vy[idx][:, None]) ** 2 + (cc[None, :, 1] - vx[idx][:, None]) ** 2).argmin(1)
        uv[idx, 0] = (vk[idx] - KH) * dz; uv[idx, 1] = ((s[i1] - s[i0] + L / 2) % L - L / 2) * SIGN
    M['skin'] = pack(sv, sf, uv=uv)
    fibline = [[float(contour(k)[0][contour(k)[2], 1] * px), float(contour(k)[0][contour(k)[2], 0] * px), float(-k * dz)] for k in range(KH, KL, max(G.k(4), 1))]
    PF = []
    for c in PJ['perfs']:
        p = np.array(c['path'], float)
        if len(p) > 5: p = ndi.gaussian_filter1d(p, 1.5, axis=0, mode='nearest')
        pts = xyz(p[:, 0], p[:, 1], p[:, 2])[::2]; sk = c['skin_yx']; k, y, x = c['pt']
        PF.append(dict(id=c['id'], src=c['src'], grade=c['grade'], u=c['dist_fh_mm'], v=c['off_post_mm'], depth=c['depth_mm'], len=c['len_mm'], frac=c['frac'], gap=c['gap_mm'],
                       ea=c['meanEA'], endea=c['endEA'], join_u=round((c['join_k'] - KH) * dz, 1), out_vox=c['out_vox'], exit=[round(x * px, 1), round(y * px, 1), round(-k * dz, 1)],
                       skin=[round(sk[1] * px, 1), round(sk[0] * px, 1), round(-k * dz, 1)], path=np.round(pts, 1).tolist(), k=k))
    tr = jload(f'{out}/trunks.json')
    def cl(name, k0, k1):
        a = np.array([[q[0], q[1], q[2]] for q in tr[name] if k0 <= q[0] <= k1], float); a[:, 1:] = ndi.gaussian_filter1d(a[:, 1:], 3, axis=0, mode='nearest')
        return np.round(xyz(a[:, 0], a[:, 1], a[:, 2]), 1).tolist()
    k0p = max(KH - G.k(19), 0); kend = min(KL - G.k(26), K - 1)
    D = dict(meshes=M, perfs=PF, fibline=fibline, cl=dict(PER=cl('PER', kP, KL - G.k(32)), POP=cl('PTA', k0p, kP), ATA=cl('ATA', kA, kend), PTA=cl('PTA', kP, kend)),
             meta=dict(KH=KH, KL=KL, dz=dz, px=px, fib_len=round((KL - KH) * dz), tp_u=round((kP - KH) * dz, 1), ata_u=round((kA - KH) * dz, 1), per_k0=kP, pop_k0=k0p,
                       version=__version__, side=cfg.get('side', 'right'), lateral=PJ['lateral_xy'], k_ctx=[float(kofn[0]), float(kofn[-1])],
                       keep_mm=10 * cfg.get('osteotomy_margin_cm', 6.0), paddle_mm=cfg.get('paddle_mm', [120, 60]), synthetic=bool(cfg.get('synthetic', False))))
    # every CTA slice (registered arterial phase) along every candidate, stored once and shared; a candidate shows a 118 mm window of it. Distance of the path to the fibula
    cta = np.load(f'{out}/cta_reg.npy', mmap_mode='r'); c0, c1 = max(KH - G.k(16), 0), min(KL + G.k(14), K)
    kp = [-q[2] / dz for p in PF for q in p['path'] + [p['exit']]] or [c0]; d0, d1 = max(min(c0, int(min(kp)) - 1), 0), min(max(c1, int(max(kp)) + 2), K)      # all sources, also above the fibular head
    fd = ndi.distance_transform_edt(~fib[d0:d1], sampling=(dz, px, px)).astype(np.float32); SZ, COLS, PER_SHEET = min(int(round(118 / px)), *cta.shape[1:]), 6, 24; CS, URI = {}, []
    def win(im, lo=-100, hi=350): return (np.clip((im - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    for p in PF:
        pts = np.array(p['path'] + [p['exit']], float); k = -pts[:, 2] / dz; y = pts[:, 1] / px; x = pts[:, 0] / px
        k0 = max(int(np.floor(k.min())) - 4, 0); k1 = min(int(np.ceil(k.max())) + 4, K - 1); km = int(round(k.mean()))
        cy, cx = ndi.center_of_mass(body[km]); yy0 = int(np.clip(round(cy - SZ / 2), 0, cta.shape[1] - SZ)); xx0 = int(np.clip(round(cx - SZ / 2), 0, cta.shape[2] - SZ))
        ki = np.clip(np.round(k).astype(int) - d0, 0, d1 - d0 - 1); yi = np.clip(np.round(y).astype(int), 0, fd.shape[1] - 1); xi = np.clip(np.round(x).astype(int), 0, fd.shape[2] - 1)
        d = fd[ki, yi, xi]; seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
        CS[str(p['id'])] = dict(k0=k0, n=k1 - k0 + 1, x0=xx0, y0=yy0, size=SZ, fd=np.round(d, 1).tolist(), cum=np.round(cum, 1).tolist(),
                                near_fib_mm=round(float(seg[(d[:-1] < 3) | (d[1:] < 3)].sum()), 1), min_fd=round(float(d.min()), 1))
    H, W = cta.shape[1:]; s0 = min((c['k0'] for c in CS.values()), default=0); s1 = max((c['k0'] + c['n'] for c in CS.values()), default=0)
    for a in range(s0, s1, PER_SHEET):
        ks = range(a, min(a + PER_SHEET, s1)); sheet = Image.new('L', (W * COLS, H * ((len(ks) + COLS - 1) // COLS)))
        for i, q in enumerate(ks): sheet.paste(Image.fromarray(win(np.asarray(cta[q], np.float32))), ((i % COLS) * W, (i // COLS) * H))
        buf = io.BytesIO(); sheet.save(buf, 'JPEG', quality=84); URI.append('data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode())
    tib = bone & ~fib; cen = dict(k0=c0, fib=[], tib=[])
    for q in range(c0, c1):
        f = ndi.center_of_mass(fib[q]) if fib[q].any() else (np.nan, np.nan); bl, n = ndi.label(tib[q])
        t = ndi.center_of_mass(tib[q], bl, int(np.argmax(ndi.sum(tib[q], bl, range(1, n + 1)))) + 1) if n else (np.nan, np.nan)
        cen['fib'].append([None, None] if np.isnan(f[0]) else [round(f[1] * px, 1), round(f[0] * px, 1)]); cen['tib'].append([None, None] if np.isnan(t[0]) else [round(t[1] * px, 1), round(t[0] * px, 1)])
    D['cs'] = CS; D['cen'] = cen; D['csimg'] = dict(k0=s0, per=PER_SHEET, cols=COLS, w=W, h=H, img=URI)
    jdump(D, f'{out}/data.json')
    log = dict(meshes={n: [m['nv'], m['nf']] for n, m in M.items()}, perfs=len(PF), cs_candidates=len(CS), cs_slices=s1 - s0, cs_MB=round(sum(map(len, URI)) / 1e6, 1))
    jdump(log, f'{out}/s08_log.json', indent=1); return log
