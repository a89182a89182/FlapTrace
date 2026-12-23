"""3D model, CTA slice sheets, ruler map, tables and the offline planner page for the soft-tissue flap mapper.

SPDX-License-Identifier: GPL-3.0-only
"""
import os, io, json, csv, time, base64, math, numpy as np, scipy.ndimage as ndi
from skimage import measure
from skimage.filters import apply_hysteresis_threshold
from PIL import Image
import fast_simplification as fs
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from st_core import __version__, jdump

HERE = os.path.dirname(os.path.abspath(__file__))
LIBS = os.path.normpath(os.path.join(HERE, '..', 'pipeline_v1', 'ctmap', 'web', 'libs_three_r147.html'))
TEMPLATE = os.path.join(HERE, 'web', 'planner_template.html')

TITLE = dict(ALT='FlapTrace — Anterolateral Thigh (ALT) Flap 3D Planner (Research Prototype)', DIEP='FlapTrace — DIEP Flap 3D Planner (Research Prototype)')
PROTOTYPE = 'Research prototype, not for clinical use. Check source slices and Doppler.'
SRC_STYLE = {
    'LCFA-d': dict(name='LCFA descending branch', color='#ff8c42', flap=True),
    'LCFA': dict(name='LCFA trunk / transverse part', color='#ffd166', flap=True),
    'FEM': dict(name='Femoral / profunda trunks (not ALT pedicle)', color='#7f8fa6', flap=False),
    'DIEA-R': dict(name='Right DIEA', color='#ff5d73', flap=True),
    'DIEA-L': dict(name='Left DIEA', color='#4cc9f0', flap=True),
    'OTHER': dict(name='Other source (iliac / femoral trunks)', color='#7f8fa6', flap=False),
}


def enc(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ============================================================================================ meshes
def mesh(mask, R, step, sig, target):
    m = ndi.gaussian_filter(mask.astype(np.float32), sig)
    if step > 1: m = m[::step, ::step, ::step]
    if m.max() < 0.5: return None
    v, f, _, _ = measure.marching_cubes(np.pad(m, 1), 0.5); v = (v - 1) * step
    if target and len(f) > target:
        v, f = fs.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - target / len(f))
    return v.astype(np.float32), f.astype(np.uint32)


def pack(vf, R, uv=None):
    v, f = vf; xyz = R.mm(v[:, 0], v[:, 1], v[:, 2]).astype(np.float32)
    d = dict(v=enc(xyz), f=enc(f), nv=len(v), nf=len(f))
    if uv is not None: d['uv'] = enc(uv.astype(np.float32))
    return d


def skin_uv(vf, frame):
    v = vf[0]; K = frame.body.shape[0]; uv = np.zeros((len(v), 2), np.float32)
    kk = np.clip(np.round(v[:, 0]).astype(int), 0, K - 1)
    for k in np.unique(kk):
        i = np.where(kk == k)[0]; d, sk = frame.arc(k, v[i, 1], v[i, 2]); uv[i, 1] = d
        uv[i, 0] = [frame.long(k, y, x) for y, x in zip(v[i, 1], v[i, 2])]
    return uv


def smooth_path(p, sig=1.5):
    p = np.asarray(p, float)
    return ndi.gaussian_filter1d(p, sig, axis=0, mode='nearest') if len(p) > 5 else p


# ============================================================================================ slice sheets
def slice_sheets(perfs, R, full_cta, size_mm=86, cols=6, max_tiles=24):
    """Raw arterial-phase axial slices along each perforator (origin -> fascial exit), one JPEG sheet per perforator."""
    CS = {}
    K, ny, nx = full_cta.shape; size = min(int(round(size_mm / R.px)), ny, nx)

    def win(im, lo=-100, hi=400):
        return (np.clip((im - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    for c in perfs:
        p = np.array(c['path'], float) + [R.k0, R.y0, R.x0]            # global voxels
        k = p[:, 0]; ka = max(int(np.floor(k.min())) - 3, 0); kb = min(int(np.ceil(k.max())) + 3, K - 1)
        n_all = kb - ka + 1; step = max(1, math.ceil(n_all / max_tiles)); ks = list(range(ka, kb + 1, step))
        cy, cx = p[:, 1].mean(), p[:, 2].mean()
        y0 = int(np.clip(round(cy - size / 2), 0, ny - size)); x0 = int(np.clip(round(cx - size / 2), 0, nx - size))
        rows = (len(ks) + cols - 1) // cols; sheet = Image.new('L', (size * cols, size * rows)); marks = []
        for i, q in enumerate(ks):
            sheet.paste(Image.fromarray(win(np.asarray(full_cta[q, y0:y0 + size, x0:x0 + size], np.float32))), ((i % cols) * size, (i // cols) * size))
            sel = np.abs(k - q) <= max(step / 2, 0.5)
            marks.append([round(float(p[sel, 1].mean() - y0), 1), round(float(p[sel, 2].mean() - x0), 1)] if sel.any() else None)
        ex = int(np.argmin([abs(q - (c['pt'][0] + R.k0)) for q in ks])); og = int(np.argmin([abs(q - (c['join'][0] + R.k0)) for q in ks]))
        sk = c['skin_yx']; skin = [round(sk[0] + R.y0 - y0, 1), round(sk[1] + R.x0 - x0, 1)]
        buf = io.BytesIO(); sheet.save(buf, 'JPEG', quality=78, optimize=True)
        CS[str(c['id'])] = dict(k=ks, size=size, cols=cols, x0=x0, y0=y0, marks=marks, exit_i=ex, origin_i=og, skin=skin,
                                img='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode())
    return CS


# ============================================================================================ shared outputs
def perf_records(r, flap):
    R = r['R']; out = []
    for c in r['perfs']:
        p = smooth_path(c['path']); pts = R.mm(p[:, 0], p[:, 1], p[:, 2])[::2]
        k, y, x = c['pt']; sk = c['skin_yx']
        out.append(dict(id=c['id'], src=c['src'], grade=c['grade'], u=c['u_mm'], v=c['v_mm'], depth=c['depth_mm'], len=c['len_mm'], frac=c['frac'], gap=c['gap_mm'],
                        ea=c['meanEA'], el=c['meanEL'], av=c['AV'], dom=c['dominance'], chk=int(c['manual_check']), course=c['course'], row=c.get('row'), fat=c['fat_frac'],
                        pj=c.get('ped_join_mm'), ptot=c.get('pedicle_total_mm'), umid=c.get('u_from_mid_mm'), score=c['score'],
                        exit=np.round(R.mm(k, y, x), 1).tolist(), skin=np.round(R.mm(k, sk[0], sk[1]), 1).tolist(),
                        path=np.round(pts, 1).tolist(), k=int(k + R.k0), y=int(y + R.y0), x=int(x + R.x0)))
    return out


def write_table(r, path, flap):
    hdr = ['id', 'source', 'grade', 'course', 'row' if flap == 'DIEP' else 'u_from_axis_midpoint_mm',
           'long_mm' if flap == 'ALT' else 'vert_from_umbilicus_mm', 'skin_offset_mm', 'depth_fascia_to_skin_mm', 'subfascial_path_mm',
           'pedicle_to_junction_mm', 'pedicle_total_mm', 'vessel_fraction', 'max_gap_mm', 'mean_EA_HU', 'mean_EL_HU', 'A_minus_V_HU',
           'phase_dominance', 'fat_fraction_last25mm', 'manual_check', 'k_global', 'y', 'x']
    R = r['R']
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(hdr)
        for c in r['perfs']:
            k, y, x = c['pt']
            w.writerow([c['id'], c['src'], c['grade'], c['course'], c.get('row') if flap == 'DIEP' else c.get('u_from_mid_mm'), c['u_mm'], c['v_mm'], c['depth_mm'],
                        c['len_mm'], c.get('ped_join_mm'), c.get('pedicle_total_mm'), c['frac'], c['gap_mm'], c['meanEA'], c['meanEL'], c['AV'], c['dominance'],
                        c['fat_frac'], 'yes' if c['manual_check'] else 'no', k + R.k0, y + R.y0, x + R.x0])


def project_to_skin(frame, path):
    out = []
    for k, y, x in np.asarray(path):
        d, sk = frame.arc(k, [y], [x]); out.append((frame.long(k, sk[0, 0], sk[0, 1]), float(d[0])))
    return np.array(out)


PHASE_ORDER = {'arterial': 0, 'mixed': 0, 'indeterminate': 1, 'venous': 2}


def rank_candidates(perfs, flap_srcs, n=3, prefer=None):
    """Top n grade A/B candidates of the flap pedicle, by image quality only; not a clinical recommendation. Paths with a clean
    arterial or mixed phase pattern always come before indeterminate ones, and those before venous ones.
    prefer: (source, key) ranked first within a grade, e.g. ALT descending-branch candidates near the axis midpoint."""
    src, key = prefer or (None, lambda c: 0)
    L = [c for c in perfs if c['src'] in flap_srcs and c['grade'] in 'AB']
    L.sort(key=lambda c: (PHASE_ORDER[c['dominance']], 'AB'.index(c['grade']), c['src'] != src, key(c), c['score'] - (0.5 if c['dominance'] == 'arterial' else 0), c['id']))
    return L[:n]


def fill_html(D, out_html, title):
    def text(p):
        with open(p, encoding='utf-8') as fh: return fh.read()
    t, libs = text(TEMPLATE), text(LIBS)
    data = json.dumps(D, separators=(',', ':')).replace('</', '<\\/')
    html = t.replace('/*TITLE*/', title).replace('/*LIBS*/', libs, 1).replace('/*DATA*/', data, 1)
    with open(out_html, 'w', encoding='utf-8') as fh: fh.write(html)
    return len(html)


def collections_counter(a):
    d = {}
    for x in a: d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items()))


def vessels_mesh(M, R, region=None):
    skin_in = ndi.binary_erosion(M['body'], structure=np.ones((1, 3, 3)), iterations=2)
    base = np.where(skin_in & ~M['bone'], M['W'], 0)
    if region is not None: base = np.where(region, base, 0)
    Vd = apply_hysteresis_threshold(base, 3.5, 9)
    return mesh(Vd, R, 1, 0.6, 70000)


# ============================================================================================ ALT
def build_alt(r, comp, cfg, full, out, T0):
    t = time.perf_counter(); R, M, F = r['R'], r['M'], r['frame']; pre = cfg.get('prefix', 'alt')
    side = r['side']; lat = 1 if side == 'left' else -1
    ped = np.array(r['pedicle']['path']); seg = np.array(r['pedicle']['seg'])
    meshes = {}
    Kn = R.k1 - R.k0
    body_safe = M['body'].copy()
    # Privacy trim: mask out proximal-medial groin/perineal skin corner in upper 18% of thigh slab
    k_groin = int(round(0.18 * Kn))
    if k_groin > 0:
        for kk_i in range(min(k_groin, Kn)):
            xs = np.where(body_safe[kk_i])[1]
            if len(xs) > 10:
                if side == 'right':
                    x_cut = int(np.percentile(xs, 78))
                    body_safe[kk_i, :, x_cut:] = False
                else:
                    x_cut = int(np.percentile(xs, 22))
                    body_safe[kk_i, :, :x_cut] = False
    sk = mesh(body_safe, R, 2, 1.2, 60000); meshes['skin'] = pack(sk, R, skin_uv(sk, F))
    meshes['muscle'] = pack(mesh(M['deep'], R, 2, 1.2, 50000), R)
    meshes['bone'] = pack(mesh(M['bone'], R, 2, 1.0, 40000), R)
    meshes['vessels'] = pack(vessels_mesh(M, R), R)
    # pedicles: source trunk (grey), LCFA proximal, descending
    trunk = np.array(r['pedicle']['trunk'])
    pedl = []
    if len(trunk) > 1: pedl.append(dict(name='Femoral / profunda trunk to LCFA origin', color='#c8d0dc', r=1.6, pts=np.round(R.mm(*smooth_path(trunk, 2).T), 1).tolist()))
    for nm in ('LCFA', 'LCFA-d'):
        q = ped[seg == nm]
        if nm == 'LCFA-d' and (seg == 'LCFA').any(): q = np.concatenate([ped[seg == 'LCFA'][-1:], q])
        if len(q) > 1: pedl.append(dict(name=SRC_STYLE[nm]['name'], color=SRC_STYLE[nm]['color'], r=1.9, pts=np.round(R.mm(*smooth_path(q, 2).T), 1).tolist()))
    # landmarks: ASIS, patella superior pole, axis line on skin, midpoint
    L = r['landmarks']; A = np.array(r['axis']['A']); P = np.array(r['axis']['P'])
    g2mm = lambda kyx: [round(kyx[2] * R.px, 1), round(kyx[1] * R.px, 1), round(-kyx[0] * R.dz, 1)]
    marks = [dict(name='ASIS', p=g2mm(L['ASIS']), color='#9fd3ff'), dict(name='Patella (sup. pole)', p=g2mm(L['patella']['sup_pole']), color='#9fd3ff')]
    Kn = R.k1 - R.k0; lines = []
    kk = [k for k in range(0, Kn, 3)]
    pts = [F.ref_point(k) for k in kk]
    lines.append(dict(name='ASIS-patella axis (skin)', color='#ffffff', dashed=True, pts=np.round(R.mm(np.array(kk), *np.array(pts).T), 1).tolist()))
    mid_k = (A[0] + P[0]) / 2 / R.dz - R.k0
    if 0 <= mid_k < Kn:
        q = F.ref_point(int(mid_k)); marks.append(dict(name='Axis midpoint', p=np.round(R.mm(mid_k, q[0], q[1]), 1).tolist(), color='#ffe08a'))
    perfs = perf_records(r, 'ALT')
    rec = rank_candidates(r['perfs'], ('LCFA', 'LCFA-d'), prefer=('LCFA-d', lambda c: abs(c['u_from_mid_mm']) // 30))
    CS = slice_sheets(r['perfs'], R, full['cta'])
    srcs = {k: SRC_STYLE[k] for k in r['names'][1:]}
    view_lat = [lat, 0, 0]
    D = dict(meta=dict(flap='ALT', title=cfg.get('title', TITLE['ALT']), side=side, px=R.px, dz=R.dz, u_name='Distance from ASIS along ASIS-patella axis',
                       u_unit='cm', v_name='Skin offset from axis line', v_pos='lateral', v_neg='medial', axis_len=L['axis_len_mm'],
                       views=dict(anterior=[0, -1, 0.15], lateral=[lat, -0.25, 0.1], medial=[-lat, -0.25, 0.1], oblique=[0.7 * lat, -0.7, 0.35]),
                       pedicle=dict(length=r['pedicle']['length_mm'], dominance=r['pedicle']['dominance'], ea=r['pedicle']['meanEA'], el=r['pedicle']['meanEL'],
                                    caliber=r['pedicle']['caliber_origin_mm'], origin_k=r['pedicle']['origin_k']),
                       sides=comp, flap_srcs=['LCFA', 'LCFA-d']),
             meshes=meshes, layers=[['skin', 'Skin', '#e8b89a', 0.3, 1], ['muscle', 'Muscle compartment (subfascial)', '#9c4a44', 0.35, 1],
                                    ['bone', 'Femur / pelvis (orientation)', '#e9e3d0', 1, 0], ['vessels', 'All enhancing vessels (W>3.5)', '#b04050', 0.7, 0]],
             pedicles=pedl, perfs=perfs, src=srcs, marks=marks, lines=lines, cs=CS, rec=[c['id'] for c in rec])
    html = os.path.join(out, f'{pre}_planner.html'); nbytes = fill_html(D, html, cfg.get('title', TITLE['ALT']))
    # ruler map
    ruler_alt(r, os.path.join(out, f'{pre}_ruler_map.png'), rec)
    write_table(r, os.path.join(out, f'{pre}_perforator_table.csv'), 'ALT')
    summary(r, cfg, out, pre, T0, extra=dict(pedicle_uv={nm: np.round(project_to_skin(F, ped[seg == nm][::3]), 1).tolist() for nm in ('LCFA', 'LCFA-d') if (seg == nm).sum() > 2}, side_selection=comp, chosen_side=side, landmarks=L, pedicle={k: v for k, v in r['pedicle'].items() if k not in ('path', 'seg', 'trunk')}),
            rec=rec, nbytes=nbytes, flap_srcs=('LCFA', 'LCFA-d'))
    log(f'  model/report {time.perf_counter() - t:.1f} s')


def ruler_alt(r, path, rec):
    F = r['frame']; L = r['landmarks']; ax_cm = L['axis_len_mm'] / 10; P = r['perfs']
    fig, ax = plt.subplots(figsize=(8, 11), dpi=150)
    ax.add_patch(Ellipse((0, ax_cm / 2), 60, 6, fc='#fdf3d0', ec='#c9a227', lw=1, zorder=0))
    ax.text(-32, ax_cm / 2 + 4.2, '3 cm radius around\naxis midpoint', fontsize=9, ha='right', color='#7a5a00')
    ax.axvline(0, color='k', ls='--', lw=1); ax.axhline(ax_cm / 2, color='#c9a227', ls=':', lw=1)
    ped = np.array(r['pedicle']['path']); seg = np.array(r['pedicle']['seg'])
    for nm in ('LCFA', 'LCFA-d'):
        q = ped[seg == nm]
        if len(q) > 2:
            uv = project_to_skin(F, q[::3]); ax.plot(uv[:, 1], uv[:, 0] / 10, color=SRC_STYLE[nm]['color'], lw=2.2, alpha=.8, zorder=1)
    for c in P:
        if c['grade'] == 'C' and not c['src'].startswith('LCFA'): continue
        x, y = c['v_mm'], c['u_mm'] / 10
        s, a = {'A': (120, 1), 'B': (50, 1), 'C': (20, .55)}[c['grade']]
        mk = 'o' if c['course'] == 'musculocutaneous' else 'D'
        ax.scatter(x, y, s=s, c=SRC_STYLE[c['src']]['color'], marker=mk, alpha=a, edgecolors='k' if c['grade'] == 'A' else 'none', linewidths=1.2, zorder=3)
        ax.annotate(str(c['id']) + ('?' if c['manual_check'] else ''), (x, y), xytext=(6, -3), textcoords='offset points', fontsize=9, fontweight='bold' if c in rec else 'normal')
    vmax = 20 * math.ceil(max([abs(c['v_mm']) for c in P] + [80]) / 20)
    ax.set_xlim(-vmax, vmax); ax.set_ylim(ax_cm + 2, -1); ax.grid(alpha=.3)
    ax.set_xticks(range(-vmax, vmax + 1, 20)); ax.set_yticks(range(0, int(ax_cm) + 2, 2))
    ax.set_xlabel('Skin arc offset from ASIS-patella axis line (mm)    medial / anterior  <-  0  ->  lateral / posterior')
    ax.set_ylabel('Distance along ASIS -> superior patella axis (cm), proximal at top')
    ax.scatter([0], [0], marker='^', s=90, c='#1f77b4', zorder=4); ax.annotate('ASIS', (0, 0), xytext=(6, 4), textcoords='offset points', fontsize=10)
    ax.scatter([0], [ax_cm], marker='v', s=90, c='#1f77b4', zorder=4); ax.annotate('Patella', (0, ax_cm), xytext=(6, -8), textcoords='offset points', fontsize=10)
    ax.set_title(f'FlapTrace | {r["side"].capitalize()} thigh ALT: fascial exit candidates on the unrolled skin\n'
                 f'pedicle {r["pedicle"]["length_mm"]:.0f} mm from LCFA origin ({r["pedicle"]["dominance"]} enhancement)\n{PROTOTYPE}', fontsize=9.5)
    h = [Line2D([], [], marker='o', ls='', color=SRC_STYLE[k]['color'], label=SRC_STYLE[k]['name']) for k in ('LCFA-d', 'LCFA', 'FEM')]
    h += [Line2D([], [], marker='D', ls='', color='gray', label='septocutaneous (fat plane)'), Line2D([], [], marker='o', ls='', color='gray', label='musculocutaneous'),
          Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=10, label='grade A (large, black edge)'), Line2D([], [], ls='', marker='$?$', color='k', label='phase indeterminate or venous: check slices'), Line2D([], [], color=SRC_STYLE['LCFA-d']['color'], lw=2, label='LCFA course projected to skin')]
    ax.legend(handles=h, loc='lower left', fontsize=9, framealpha=.92); fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ============================================================================================ DIEP
def build_diep(r, cfg, full, out, T0):
    t = time.perf_counter(); R, M, F = r['R'], r['M'], r['frame']; pre = cfg.get('prefix', 'diep')
    meshes = {}
    Kn = R.k1 - R.k0
    Cy = F.Cc[:, 0]; xm = F.Cc[0, 1]
    yy, xx = np.mgrid[:M['W'].shape[1], :M['W'].shape[2]]
    ant = yy[None] < Cy[:, None, None]
    # Privacy trim: strictly truncate abdominal skin mesh above pubic symphysis (exclude subpubic/perineal region)
    body_safe = M['body'].copy()
    if r['landmarks'].get('pubis'):
        k_pub_local = max(int(r['landmarks']['pubis'][0] - R.k0) - 3, 10)
        body_safe[k_pub_local:] = False
    sk = mesh(body_safe, R, 2, 1.2, 70000); meshes['skin'] = pack(sk, R, skin_uv(sk, F))
    wall = M['deep'] & (M['din'] <= 22) & ant & (M['sp1'] > 10) & (M['sp1'] < 110) & ~ndi.binary_dilation(M['bone'], iterations=2)
    wall = ndi.binary_opening(wall, structure=np.ones((1, 3, 3)))
    meshes['muscle'] = pack(mesh(wall, R, 2, 1.0, 50000), R)
    meshes['bone'] = pack(mesh(M['bone'], R, 2, 1.0, 50000), R)
    region = ant & ((M['din'] <= 35) | ~M['deep'])
    tube = np.zeros(M['W'].shape, bool)
    for p in r['pedicles'].values():
        q = np.array(p['path'] + p['trunk']); tube[tuple(q.T)] = True
    region |= ndi.binary_dilation(tube, iterations=6)
    meshes['vessels'] = pack(vessels_mesh(M, R, region), R)
    pedl = []
    for side, p in r['pedicles'].items():
        nm = 'DIEA-R' if side == 'right' else 'DIEA-L'
        if len(p['trunk']) > 1: pedl.append(dict(name=f'{side.capitalize()} external iliac / femoral trunk', color='#c8d0dc', r=2.2, pts=np.round(R.mm(*smooth_path(p['trunk'], 2).T), 1).tolist()))
        pedl.append(dict(name=SRC_STYLE[nm]['name'] + ' pedicle', color=SRC_STYLE[nm]['color'], r=1.8, pts=np.round(R.mm(*smooth_path(p['path'], 2).T), 1).tolist()))
    L = r['landmarks']
    g2mm = lambda kyx: [round(kyx[2] * R.px, 1), round(kyx[1] * R.px, 1), round(-kyx[0] * R.dz, 1)]
    marks = [dict(name='Umbilicus', p=g2mm(L['umbilicus']), color='#ffe08a')]
    for s, a in L['ASIS'].items(): marks.append(dict(name=f'ASIS {s[0].upper()}', p=g2mm(a), color='#9fd3ff'))
    if L['pubis']: marks.append(dict(name='Pubic symphysis', p=g2mm(L['pubis']), color='#9fd3ff'))
    kk = list(range(0, Kn, 3)); pts = [F.ref_point(k) for k in kk]
    lines = [dict(name='Midline (skin)', color='#ffffff', dashed=True, pts=np.round(R.mm(np.array(kk), *np.array(pts).T), 1).tolist())]
    perfs = perf_records(r, 'DIEP')
    rec = rank_candidates(r['perfs'], ('DIEA-R', 'DIEA-L'), n=4)
    CS = slice_sheets(r['perfs'], R, full['cta'], size_mm=96)
    srcs = {k: SRC_STYLE[k] for k in r['names'][1:]}
    D = dict(meta=dict(flap='DIEP', title=cfg.get('title', TITLE['DIEP']), px=R.px, dz=R.dz, u_name='Vertical distance from umbilicus (+ caudal)', u_unit='cm',
                       v_name='Horizontal skin offset from midline', v_pos='patient left', v_neg='patient right',
                       views=dict(anterior=[0, -1, 0.1], right=[-1, -0.3, 0.1], left=[1, -0.3, 0.1], oblique=[0.5, -0.8, 0.45]),
                       pedicles={s: dict(length=p['length_mm'], dominance=p['dominance'], ea=p['meanEA'], el=p['meanEL'], caliber=p['caliber_origin_mm'],
                                         origin_k=p['origin_k'], cranial_k=p['cranial_k']) for s, p in r['pedicles'].items()},
                       flap_srcs=['DIEA-R', 'DIEA-L']),
             meshes=meshes, layers=[['skin', 'Abdominal skin', '#e8b89a', 0.3, 1], ['muscle', 'Rectus / anterior wall muscle (deep fascia layer)', '#9c4a44', 0.45, 1],
                                    ['bone', 'Pelvis / spine (orientation)', '#e9e3d0', 1, 0], ['vessels', 'All enhancing vessels (W>3.5)', '#b04050', 0.7, 0]],
             pedicles=pedl, perfs=perfs, src=srcs, marks=marks, lines=lines, cs=CS, rec=[c['id'] for c in rec])
    html = os.path.join(out, f'{pre}_planner.html'); nbytes = fill_html(D, html, cfg.get('title', TITLE['DIEP']))
    ruler_diep(r, os.path.join(out, f'{pre}_ruler_map.png'), rec)
    write_table(r, os.path.join(out, f'{pre}_perforator_table.csv'), 'DIEP')
    summary(r, cfg, out, pre, T0, extra=dict(pedicle_uv={s: np.round(project_to_skin(F, np.array(p['path'])[::3]), 1).tolist() for s, p in r['pedicles'].items()}, landmarks=L, pedicles={s: {k: v for k, v in p.items() if k not in ('path', 'trunk', 'cum')} for s, p in r['pedicles'].items()}),
            rec=rec, nbytes=nbytes, flap_srcs=('DIEA-R', 'DIEA-L'))
    log(f'  model/report {time.perf_counter() - t:.1f} s')


def ruler_diep(r, path, rec):
    F = r['frame']; L = r['landmarks']; R = r['R']; P = r['perfs']
    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=150)
    ax.axvline(0, color='k', ls='--', lw=1); ax.axhline(0, color='#c9a227', ls=':', lw=1)
    for s, a in L['ASIS'].items():
        u = (a[0] - L['umbilicus'][0]) * R.dz / 10; ax.axhline(u, color='#1f77b4', ls=':', lw=.8)
        ax.text(-148 if s == 'right' else 100, u - 0.25, f'ASIS {s} level', fontsize=9, color='#1f77b4')
    if L['pubis']:
        u = (L['pubis'][0] - L['umbilicus'][0]) * R.dz / 10; ax.axhline(u, color='#555', ls=':', lw=.8); ax.text(4, u - 0.25, 'pubic symphysis', fontsize=9, color='#555')
    for side, p in r['pedicles'].items():
        nm = 'DIEA-R' if side == 'right' else 'DIEA-L'; q = np.array(p['path'])
        uv = project_to_skin(F, q[::3]); ax.plot(uv[:, 1], uv[:, 0] / 10, color=SRC_STYLE[nm]['color'], lw=2.2, alpha=.75, zorder=1)
    for c in P:
        if c['grade'] == 'C' and not c['src'].startswith('DIEA'): continue
        x, y = c['v_mm'], c['u_mm'] / 10
        s, a = {'A': (120, 1), 'B': (50, 1), 'C': (20, .55)}[c['grade']]
        mk = '^' if c.get('row') == 'lateral' else 'o'
        ax.scatter(x, y, s=s, c=SRC_STYLE[c['src']]['color'], marker=mk, alpha=a, edgecolors='k' if c['grade'] == 'A' else 'none', linewidths=1.2, zorder=3)
        ax.annotate(str(c['id']) + ('?' if c['manual_check'] else ''), (x, y), xytext=(6, -3), textcoords='offset points', fontsize=9, fontweight='bold' if c in rec else 'normal')
    ax.scatter([0], [0], marker='*', s=220, c='#c9a227', edgecolors='k', zorder=4); ax.annotate('umbilicus', (0, 0), xytext=(8, -8), textcoords='offset points', fontsize=10)
    us = [c['u_mm'] / 10 for c in P] + [0]
    if L['pubis']: us.append((L['pubis'][0] - L['umbilicus'][0]) * R.dz / 10)
    ax.set_xlim(-150, 150); ax.set_ylim(max(us) + 1.5, min(us) - 1.5); ax.grid(alpha=.3); ax.set_xticks(range(-150, 151, 20))
    ax.set_xlabel("Horizontal skin arc offset from midline (mm)     patient RIGHT  <-  0  ->  patient LEFT   (viewed from the front)")
    ax.set_ylabel('Vertical distance from umbilicus (cm), + caudal')
    ttl = ', '.join(f'{s} DIEA {p["length_mm"]:.0f} mm ({p["dominance"]})' for s, p in r['pedicles'].items())
    ax.set_title(f'FlapTrace | DIEP: fascial exit candidates on the unrolled lower abdominal skin\n{ttl}. {PROTOTYPE}', fontsize=9.5)
    h = [Line2D([], [], marker='o', ls='', color=SRC_STYLE[k]['color'], label=SRC_STYLE[k]['name']) for k in ('DIEA-R', 'DIEA-L', 'OTHER')]
    h += [Line2D([], [], marker='o', ls='', color='gray', label='medial row'), Line2D([], [], marker='^', ls='', color='gray', label='lateral row'),
          Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=10, label='grade A (large, black edge)'), Line2D([], [], ls='', marker='$?$', color='k', label='phase indeterminate or venous: check slices'), Line2D([], [], color='gray', lw=2, label='DIEA course projected to skin')]
    ax.legend(handles=h, loc='lower right', fontsize=9, framealpha=.92); fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ============================================================================================ summary
def summary(r, cfg, out, pre, T0, extra, rec, nbytes, flap_srcs):
    P = r['perfs']
    S = dict(flaptrace=__version__, case_id=cfg['case_id'], flap=cfg['flap'], generated=time.strftime('%Y-%m-%d %H:%M:%S'), resampled_series=cfg.get('_resampled', []),
             method='Triphasic subtraction (EA=CTA-Pre, EL=Late-Pre) after slab-wise 3D phase cross-correlation alignment; multiscale Hessian vessel score W; '
                    'MCP_Geometric minimum-cost tracing from fascial exits to the source pedicle; grades A/B/C.',
             registration=r['info']['registration'], vessel_score=r['info']['vessel'], region=r['info']['crop_kyx'],
             counts=dict(total=len(P), by_source_grade=collections_counter([f"{c['src']}:{c['grade']}" for c in P]),
                         flap_source_AB=sum(1 for c in P if c['src'] in flap_srcs and c['grade'] in 'AB'),
                         dominance_flap_source=collections_counter([c['dominance'] for c in P if c['src'] in flap_srcs])),
             detection=r['stats'], top_ranked_candidates=[dict(id=c['id'], src=c['src'], grade=c['grade'], u_mm=c['u_mm'], v_mm=c['v_mm'], course=c['course'], row=c.get('row'),
                                                    dominance=c['dominance'], manual_check=c['manual_check'], AV=c['AV'], len_mm=c['len_mm'], pedicle_total_mm=c.get('pedicle_total_mm')) for c in rec],
             perforators=[{k: v for k, v in c.items() if k not in ('path',)} for c in P],
             files=dict(html=f'{pre}_planner.html', ruler=f'{pre}_ruler_map.png', table=f'{pre}_perforator_table.csv'), html_bytes=nbytes,
             runtime_s=round(time.perf_counter() - T0, 1),
             caveats=['Research prototype. Ranking reflects image continuity only and is not a clinical recommendation. Every candidate must be checked on the source images and with Doppler.',
                      'Artery vs vein is reported from enhancement only (EA vs EL); venae comitantes run with the arteries and are not separated.',
                      'Fascial exits are estimated from the noncontrast fat/muscle boundary (error about 2-3 mm).'])
    S.update(extra)
    jdump(S, os.path.join(out, f'{pre}_summary.json'), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
