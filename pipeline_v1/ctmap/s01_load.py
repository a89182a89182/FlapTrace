"""Stage 1: read DICOM, select the three phases, crop the leg, save volumes in HU (int16) on the arterial grid.

Slices are held cranial first: k = 0 is the most cranial slice. If the noncontrast or delayed series has another slice
thickness, slice count, matrix or field of view, it is resampled onto the arterial grid with DICOM coordinates."""
import os, numpy as np, pydicom
from flaptrace_common import jload, jdump, resample_to_grid, same_grid


def read(root, entries, crop=None):
    """Read slices, sort cranial first. Returns the HU volume, slice z positions and the grid description."""
    sl = []
    for m in entries:
        d = pydicom.dcmread(os.path.join(root, m['file']))
        a = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept); shape = a.shape
        if crop: a = a[crop[0]:crop[1], crop[2]:crop[3]]
        sl.append((float(d.ImagePositionPatient[2]), a.astype(np.int16)))
    sl.sort(key=lambda t: -t[0]); z = np.array([t[0] for t in sl])
    g = dict(n=len(sl), z_top=float(z[0]), z_bot=float(z[-1]), dz=float(np.median(-np.diff(z))), px=float(d.PixelSpacing[0]),
             shape=list(shape), org=[float(v) for v in d.ImagePositionPatient[:2]])
    return np.stack([t[1] for t in sl]), z, g


def run(cfg, out):
    base = os.path.dirname(cfg['_path']); root = os.path.join(base, cfg['dicom_root']); man = jload(os.path.join(base, cfg['manifest']))
    i0, i1 = cfg['slice_index_range']; crop = y0, y1, x0, x1 = cfg['crop_yx']; S = cfg['series']
    in_range = lambda s: [m for m in man if m['series'] == s and i0 <= m['idx'] <= i1]
    if not in_range(S['cta']): raise ValueError(f'no slices of series {S["cta"]} in slice_index_range {i0}-{i1}: check the case file and manifest')
    cta, z, G = read(root, in_range(S['cta']), crop); np.save(f'{out}/cta.npy', cta)
    org = [G['org'][0] + x0 * G['px'], G['org'][1] + y0 * G['px']]              # first pixel of the crop, patient mm
    geo = dict(cta=G); lo_key = S.get('pre_lowres', S['pre'] + 'lo'); resampled = []
    for ph in ('pre', 'late'):
        sel = in_range(S[ph]); v, g = None, None
        if len(sel) == G['n']: v, _, g = read(root, sel, crop)
        if g is None or not same_grid(g, G):                                    # different grid: resample along DICOM x, y and z
            allm = [m for m in man if m['series'] in (S[ph], lo_key if ph == 'pre' else S[ph])]
            f, zf, gf = read(root, allm); keep = (zf <= z[0] + 2 * gf['dz']) & (zf >= z[-1] - 2 * gf['dz'])
            v = np.rint(resample_to_grid(f[keep], zf[keep], gf['px'], gf['org'], z, G['px'], org, cta.shape[1:], f'series {S[ph]}')).astype(np.int16)
            g = dict(G, resampled_from=gf); resampled.append(ph)
        np.save(f'{out}/{ph}.npy', v); geo[ph] = g
    geo.update(px=G['px'], crop_yx=list(crop), origin_xy=G['org'], resampled=resampled)
    # low-resolution whole-leg noncontrast (2 x 2 in-plane) for knee and foot context
    lo = [m for m in man if m['series'] in (S['pre'], lo_key)]
    if 'pre' in resampled:
        f, zl, gf = read(root, lo); n2 = [(s + 1) // 2 for s in G['shape']]
        v = np.rint(resample_to_grid(f, zl, gf['px'], gf['org'], zl, 2 * G['px'], G['org'], n2, 'noncontrast')).astype(np.int16)
    else:
        lo = [m for m in lo if m['idx'] % cfg.get('lowres_step', 2) == 0]; f, zl, _ = read(root, lo); v = f[:, ::2, ::2]
    np.save(f'{out}/pre_lowres.npy', v); geo['lowres'] = dict(n=len(zl), z_top=float(zl[0]), z_bot=float(zl[-1]))
    jdump(geo, f'{out}/geometry.json', indent=1); return geo
