"""FlapTrace automatic set-up: fixed anatomical rules, no AI model, no network.

1. find_series   : noncontrast / arterial / delayed series from the DICOM headers
2. find_legs     : every complete calf in the arterial series -> slice range, crop box, side
3. find_vessels  : ATA, PTA, peroneal, GSV, SSV on one mid-calf slice, checked by following each artery up and down
SPDX-License-Identifier: GPL-3.0-only
"""
import collections, itertools, os, re
import numpy as np, pydicom, scipy.ndimage as ndi
from concurrent.futures import ThreadPoolExecutor

TAGS = ['Modality', 'SeriesInstanceUID', 'SeriesNumber', 'SeriesDescription', 'ImagePositionPatient', 'ImageOrientationPatient', 'PixelSpacing',
        'Rows', 'Columns', 'ContrastBolusAgent', 'AcquisitionDate', 'AcquisitionTime', 'SeriesTime', 'ImageType']


class SetupError(Exception):
    """The scan cannot be set up safely. The message is shown to the user."""


# ------------------------------------------------------------------------------------------------ series
def scan(root):
    files = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.upper() != 'DICOMDIR']

    def rd(p):
        try: d = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=TAGS)
        except Exception: return None
        iop = [float(v) for v in d.get('ImageOrientationPatient') or []]
        if d.get('Modality') != 'CT' or len(iop) != 6 or not d.get('ImagePositionPatient') or np.abs(np.array(iop) - [1, 0, 0, 0, 1, 0]).max() > 0.02: return None
        return dict(file=os.path.relpath(p, root).replace('\\', '/'), uid=str(d.get('SeriesInstanceUID', d.get('SeriesNumber'))), num=str(d.get('SeriesNumber', '')), desc=str(d.get('SeriesDescription') or ''),
                    z=float(d.ImagePositionPatient[2]), org=[float(v) for v in d.ImagePositionPatient[:2]], px=float(d.PixelSpacing[0]), px2=float(d.PixelSpacing[1]), shape=(int(d.Rows), int(d.Columns)),
                    agent=str(d.get('ContrastBolusAgent') or '').strip(), time=str(d.get('AcquisitionDate') or '') + str(d.get('AcquisitionTime') or d.get('SeriesTime') or ''))
    with ThreadPoolExecutor(16) as ex: rows = [r for r in ex.map(rd, files) if r]
    S = collections.defaultdict(list)
    for r in rows: S[r['uid']].append(r)
    out = []
    for L in S.values():
        z = {}
        for r in L:
            q = z.setdefault(round(r['z'], 3), r)
            if q is not r: q.setdefault('dup', []).append(r['file'])                        # same position again: compared in check_geometry
        L = [z[k] for k in sorted(z, reverse=True)]
        if len(L) < 20: continue
        dz = float(np.median(-np.diff([r['z'] for r in L]))); a = L[0]
        out.append(dict(slices=L, n=len(L), dz=dz, px=a['px'], z_top=L[0]['z'], z_bot=L[-1]['z'], span=L[0]['z'] - L[-1]['z'], num=a['num'], desc=a['desc'], agent=a['agent'], time=min(r['time'] for r in L), shape=a['shape'], org=a['org']))
    return out


def phase_of(s):
    d = s['desc'].lower()
    if re.search(r'non[- ]?contrast|\bc-|c-(\s|$)|plain|w/?o\b|without', d): return 'pre'
    if re.search(r'delay|venous|\bv\+|\bv[ .]?phase|late', d): return 'late'
    if re.search(r'arter|\ba\+|\ba[ .]?phase|cta', d): return 'cta'
    return 'contrast' if s['agent'] else None


def find_series(root):
    S = [s for s in scan(root) if s['span'] >= 150]
    if not S: raise SetupError('No usable axial CT images were found. Please choose the whole DICOM folder (or disc).')
    for s in S: s['phase'] = phase_of(s)
    con = sorted([s for s in S if s['phase'] in ('cta', 'late', 'contrast')], key=lambda s: s['time'])
    if any(s['phase'] == 'contrast' for s in con):                                          # contrast given but phase not named: acquisition order
        t0 = con[0]['time'][:12]
        for s in con:
            if s['phase'] == 'contrast': s['phase'] = 'cta' if s['time'][:12] == t0 else 'late'
    cta = [s for s in S if s['phase'] == 'cta' and s['dz'] <= 2.1]
    if not cta: raise SetupError('No arterial phase with slice spacing of 2 mm or less was found, so perforators cannot be assessed.')
    ctas = sorted(cta, key=lambda s: (round(s['dz'], 2), s['px']))

    def best(ph, a):                                                                        # same z cover first, then thinnest
        c = [s for s in S if s['phase'] == ph and min(s['z_top'], a['z_top']) - max(s['z_bot'], a['z_bot']) >= 0.6 * min(a['span'], 500) and abs(s['org'][0] + s['px'] * s['shape'][1] / 2 - a['org'][0] - a['px'] * a['shape'][1] / 2) < 200]
        return min(c, key=lambda s: (round(s['dz'], 2), abs(s['px'] - a['px'])), default=None)
    out = []
    for a in ctas:
        pre, late = best('pre', a), best('late', a)
        if pre: out.append(dict(cta=a, pre=pre, late=late))
    if not out: raise SetupError('No noncontrast scan was found. The program needs it to subtract bone and calcium and cannot use the arterial phase alone.')
    return out


# ------------------------------------------------------------------------------------------------ calves
def find_legs(root, P):
    """Calf = long run of slices in which one limb holds exactly a large bone (tibia) and a smaller one (fibula) beside it."""
    s = P['cta']; step = max(1, int(round(4.0 / s['dz']))); idx = list(range(0, s['n'], step)); f = max(1, int(round(1.3 / s['px']))); q = s['px'] * f

    def rd(i):
        d = pydicom.dcmread(os.path.join(root, s['slices'][i]['file'])); a = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
        n0, n1 = a.shape[0] // f * f, a.shape[1] // f * f; return a[:n0, :n1].reshape(n0 // f, f, n1 // f, f).mean((1, 3))
    with ThreadPoolExecutor(16) as ex: V = np.stack(list(ex.map(rd, idx)))
    body = V > -250; body = ndi.binary_opening(body, np.ones((1, 5, 5)))                    # drops the thin table top
    rows = []
    for j in range(len(idx)):
        lb, n = ndi.label(ndi.binary_fill_holes(body[j])); bone, m = ndi.label(ndi.binary_closing(V[j] > 220, np.ones((3, 3))))
        if not m: continue
        ar = ndi.sum(bone > 0, bone, range(1, m + 1)) * q * q; cs = ndi.center_of_mass(bone > 0, bone, range(1, m + 1))
        big = [(ar[i], cs[i]) for i in range(m) if ar[i] >= 45]
        for at, t in big:
            if not 180 <= at <= 1500: continue
            near = [(a, c) for a, c in big if c is not t and np.hypot(c[0] - t[0], c[1] - t[1]) * q <= 65]
            if len(near) != 1: continue
            af, c = near[0]; dist = np.hypot(c[0] - t[0], c[1] - t[1]) * q
            if not (0.06 <= af / at <= 0.75 and 14 <= dist <= 60 and abs(c[1] - t[1]) * q > 8): continue
            rows.append((j, t, c, at, af))
    chains = []
    for r in rows:                                                                          # link neighbouring slices of the same limb
        c = [h for h in chains if 0 < r[0] - h[-1][0] <= 4 and np.hypot(h[-1][1][0] - r[1][0], h[-1][1][1] - r[1][1]) * q < 22 and (h[-1][2][1] - h[-1][1][1]) * (r[2][1] - r[1][1]) > 0]
        if c: min(c, key=lambda h: np.hypot(h[-1][1][0] - r[1][0], h[-1][1][1] - r[1][1])).append(r)
        else: chains.append([r])
    legs = []
    for h in chains:
        L = (h[-1][0] - h[0][0]) * step * s['dz']
        if L < min(180, 0.6 * s['span']): continue
        side = 'left' if np.median([r[2][1] - r[1][1] for r in h]) > 0 else 'right'         # fibula is lateral; +x is the patient's left
        z = lambda j: s['slices'][idx[j]]['z']; zt, zb = z(h[0][0]) + 95, z(h[-1][0]) - 95
        for o in (s, P['pre'], P['late'] or s): zt, zb = min(zt, o['z_top']), max(zb, o['z_bot'])
        zz = np.array([r['z'] for r in s['slices']]); ins = np.where((zz <= zt + 1e-3) & (zz >= zb - 1e-3))[0]
        # crop: outline of this limb over the range; the other limb is cut off half-way between both tibiae
        js = [j for j in range(len(idx)) if ins[0] <= idx[j] <= ins[-1]]; box = []; tj = np.array([r[0] for r in h]); ty = np.array([r[1] for r in h])
        for j in js:
            y, x = np.interp(j, tj, ty[:, 0]), np.interp(j, tj, ty[:, 1]); lb, n = ndi.label(ndi.binary_fill_holes(body[j])); v = lb[int(np.clip(round(y), 0, lb.shape[0] - 1)), int(np.clip(round(x), 0, lb.shape[1] - 1))]
            if v: o = ndi.find_objects((lb == v).astype(np.uint8))[0]; box.append((o[0].start, o[0].stop, o[1].start, o[1].stop, j))
        legs.append(dict(side=side, run_mm=L, i0=int(ins[0]), i1=int(ins[-1]), run_idx=(idx[h[0][0]], idx[h[-1][0]]), box=box, tib=ty, tj=tj, dz=s['dz']))
    for a in legs:
        b = np.array([t[:4] for t in a['box']], float); xl, xr = -1.0, 1e9
        for o in legs:
            if o is a: continue
            m = (np.median(a['tib'][:, 1]) + np.median(o['tib'][:, 1])) / 2
            if np.median(o['tib'][:, 1]) > np.median(a['tib'][:, 1]): xr = m
            else: xl = m
        mg = 8 / q; core = [t for t in a['box'] if a['tj'][0] <= t[4] <= a['tj'][-1]]; cb = np.array([t[:4] for t in core], float)
        y0, y1 = b[:, 0].min() - mg, b[:, 1].max() + mg; x0, x1 = max(min(b[:, 2].min(), cb[:, 2].min()) - mg, xl), min(max(b[:, 3].max(), cb[:, 3].max()) + mg, xr)
        # a foot or a table edge must not blow the box up: at most 60 mm beyond the calf outline
        e = 60 / q; y0, y1 = max(y0, cb[:, 0].min() - e), min(y1, cb[:, 1].max() + e)
        a['crop'] = [int(max(y0 * f, 0)), int(min(np.ceil(y1 * f), s['shape'][0])), int(max(x0 * f, 0)), int(min(np.ceil(x1 * f), s['shape'][1]))]

    for a in legs:
        for k in ('box', 'tib', 'tj'): a.pop(k)
    if not legs: raise SetupError('No complete calf was found (at least 18 cm showing both tibia and fibula).')
    best = {}
    for a in legs:
        if a['side'] not in best or a['run_mm'] > best[a['side']]['run_mm']: best[a['side']] = a
    return [best[k] for k in sorted(best, reverse=True)]


def check_geometry(root, P, leg):
    """Stop on geometry the pipeline cannot represent: non-square pixels, missing slices, uneven spacing, two different images at one
    position. Checks each series used for this leg, over the leg range plus the margin that resampling or a table offset can reach."""
    zc = [r['z'] for r in P['cta']['slices']]; hi, lo = zc[leg['i0']], zc[leg['i1']]; bad = []

    def pixels(f):
        d = pydicom.dcmread(os.path.join(root, f)); return d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept)
    for key, name in (('pre', 'Noncontrast'), ('cta', 'Arterial'), ('late', 'Delayed')):
        s = P[key]
        if not s: continue
        m = 0 if key == 'cta' else max(2 * s['dz'], 5) + 1e-3; L = [r for r in s['slices'] if lo - m <= r['z'] <= hi + m]; who = f'{name} (series {s["num"]})'
        q = [r for r in L if abs(r['px'] - r['px2']) > 0.001]
        if q: bad.append(f'{who}: pixels are not square ({q[0]["px"]:g} × {q[0]["px2"]:g} mm, from position z = {q[0]["z"]:.1f} mm, {len(q)} images)')
        if len(L) > 2:
            gap = -np.diff([r['z'] for r in L]); md = float(np.median(gap)); w = np.where(np.abs(gap - md) > 0.1 * md + 1e-6)[0]
            if len(w):
                g = float(gap[w[0]]); kind = 'missing images' if g > 1.5 * md else 'uneven slice spacing'
                bad.append(f'{who}: {kind}: between z = {L[w[0]]["z"]:.1f} and {L[w[0] + 1]["z"]:.1f} mm the gap is {g:.2f} mm, normally {md:.2f} mm' + (f' ({len(w)} such places)' if len(w) > 1 else ''))
        w = [r for r in L if any(not np.array_equal(pixels(r['file']), pixels(f)) for f in r.get('dup', ()))]
        if w: bad.append(f'{who}: two different images at the same position (z = {w[0]["z"]:.1f} mm' + (f', {len(w)} places)' if len(w) > 1 else ')'))
    if bad: raise SetupError('The image geometry has a problem and positions would be wrong, so the program stopped without a result. ' + '; '.join(bad) + '. Please export the complete original thin slices again.')


def manifest(P, leg):
    man = []
    for key in ('pre', 'cta', 'late'):
        s = P[key] or P['cta']
        for i, r in enumerate(s['slices']):
            if leg['i0'] <= i <= leg['i1'] or key == 'late': man.append(dict(series=key, idx=i, file=r['file']))
            elif key == 'pre': man.append(dict(series='prelo', idx=i, file=r['file']))
    return man


if __name__ == '__main__':
    import sys, time
    t = time.time(); PP = find_series(sys.argv[1]); print(len(PP), 'usable sets', round(time.time() - t, 1), 's')
    for P in PP:
        print({k: (v['num'], v['n'], round(v['dz'], 3), round(v['px'], 3)) if v else None for k, v in P.items()})
        try:
            for a in find_legs(sys.argv[1], P): print(a, round(time.time() - t, 1))
        except SetupError as e: print(e)
