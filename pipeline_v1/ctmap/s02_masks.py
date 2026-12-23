"""Stage 2: register the contrast phases to the noncontrast phase, then body, bone, deep (subfascial) and muscle masks and
the enhancement volumes EA (arterial) and EL (delayed).

The registered phases are saved as cta_reg.npy and late_reg.npy. Every later stage reads those files, so enhancement,
vessel score, traced paths, 3D surfaces and axial slice sheets share one coordinate frame."""
import numpy as np, scipy.ndimage as ndi
from skimage.registration import phase_cross_correlation
from flaptrace_common import jload, jdump, Grid, largest, enhancement, SIG_BONE_MM, SIG_FASCIA_MM


def masks(pre, G):
    body = largest(ndi.binary_opening(pre > -250, structure=G.box(2)))
    for z in range(body.shape[0]): body[z] = ndi.binary_fill_holes(body[z])
    bone = (ndi.gaussian_filter(pre, G.sig(SIG_BONE_MM)) > 180) & body
    bone = ndi.binary_closing(bone, structure=np.ones((3, 3, 3)))
    lab, n = ndi.label(bone); sz = ndi.sum(bone, lab, range(1, n + 1)); bone = np.isin(lab, 1 + np.where(sz > G.vol(2000))[0])
    for z in range(bone.shape[0]): bone[z] = ndi.binary_fill_holes(ndi.binary_closing(bone[z], structure=G.box(2)[0]))
    sp1 = ndi.gaussian_filter(pre, G.sig(SIG_FASCIA_MM))
    skin_in = ndi.binary_erosion(body, structure=np.ones((1, 3, 3)), iterations=G.n(3))
    deep = ((sp1 > -15) | bone) & skin_in
    deep = largest(ndi.binary_opening(deep, structure=G.box(1)))
    for z in range(deep.shape[0]): deep[z] = ndi.binary_fill_holes(ndi.binary_closing(deep[z], structure=G.box(2)[0]))
    deep &= skin_in
    mus = ndi.binary_erosion(deep, iterations=G.n(4)) & ~ndi.binary_dilation(bone, iterations=G.n(4)) & (sp1 > 35) & (sp1 < 70)
    return dict(body=body, bone=bone, deep=deep, mus=mus)


def run(cfg, out):
    g = jload(f'{out}/geometry.json'); G = Grid(g['px'], g['cta']['dz'])
    pre, cta, late = (np.load(f'{out}/{p}.npy').astype(np.float32) for p in ('pre', 'cta', 'late'))
    log = dict(shift_to_pre_zyx_vox={}, residual_zyx_vox={}); k0 = pre.shape[0] // 2 - 12; ref = np.clip(pre[k0:k0 + 24], -200, 600); reg = {}
    for nm, v in (('cta', cta), ('late', late)):               # rigid shift, bone-weighted, mid calf
        s, _, _ = phase_cross_correlation(ref, np.clip(v[k0:k0 + 24], -200, 600), upsample_factor=10)
        s = [round(float(x), 2) for x in s]; reg[nm] = ndi.shift(v, tuple(s), order=1, mode='nearest')
        r, _, _ = phase_cross_correlation(ref, np.clip(reg[nm][k0:k0 + 24], -200, 600), upsample_factor=10)
        log['shift_to_pre_zyx_vox'][nm] = s; log['residual_zyx_vox'][nm] = [round(float(x), 2) for x in r]
        np.save(f'{out}/{nm}_reg.npy', np.rint(reg[nm]).astype(np.int16))
    M = masks(pre, G); EA = enhancement(reg['cta'], pre, G); EL = enhancement(reg['late'], pre, G)
    e = EA[M['mus']]; med = float(np.median(e)); log.update(EA_muscle_median=med, EA_muscle_robust_sd=float(np.median(np.abs(e - med)) * 1.4826))
    for k, v in M.items(): np.save(f'{out}/{k}.npy', v)
    np.save(f'{out}/EA.npy', EA); np.save(f'{out}/EL.npy', EL)
    jdump(log, f'{out}/s02_log.json', indent=1); return log
