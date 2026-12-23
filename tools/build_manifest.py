"""Index a de-identified DICOM folder into the JSON slice manifest used by pipeline_v1.

    python tools/build_manifest.py DICOM_DIR manifest.json --pre 101 --cta 102 --late 103 [--range 0 219]

Slice order: idx 0 is the most CRANIAL slice, the same convention as k in both pipelines. After cropping,
k = idx - first index of slice_index_range. (Order comes from ImagePositionPatient z, not InstanceNumber.)
SPDX-License-Identifier: GPL-3.0-only
"""
import argparse, json, os
import pydicom

TAGS = ['SeriesNumber', 'ImagePositionPatient', 'PixelSpacing', 'Rows', 'Columns']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dicom_root'); ap.add_argument('out_json')
    for s, h in (('pre', 'noncontrast'), ('cta', 'arterial'), ('late', 'delayed')): ap.add_argument('--' + s, required=True, help=f'SeriesNumber of the {h} series')
    ap.add_argument('--range', nargs=2, type=int, default=[0, 10 ** 6], metavar=('I0', 'I1'), help='slice range on the arterial series, cranial first, inclusive')
    a = ap.parse_args(); S = {a.pre: [], a.cta: [], a.late: []}; info = {}
    for dp, dn, fns in os.walk(a.dicom_root):
        dn.sort()
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            try: d = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=TAGS)
            except Exception: continue
            sn = str(getattr(d, 'SeriesNumber', ''))
            if sn in S and 'ImagePositionPatient' in d:
                S[sn].append((float(d.ImagePositionPatient[2]), os.path.relpath(p, a.dicom_root).replace('\\', '/')))
                info[sn] = (int(d.Rows), int(d.Columns), float(d.PixelSpacing[0]))
    i0, i1 = a.range; man = []; n_cta = len(S[a.cta])
    for sn, items in S.items():
        if not items: raise SystemExit(f'No slices found for series {sn} in {a.dicom_root}')
        items.sort(key=lambda t: (-t[0], t[1]))                                  # cranial first
        dz = (items[0][0] - items[-1][0]) / max(len(items) - 1, 1); r, c, px = info[sn]
        print(f'series {sn}: {len(items)} slices, z {items[0][0]:.1f} to {items[-1][0]:.1f} mm, spacing {dz:.3f} mm, {r} x {c}, pixel {px:.3f} mm')
        for i, (_, rel) in enumerate(items):
            if i0 <= i <= i1 or len(items) != n_cta: man.append(dict(series=sn, idx=i, file=rel))       # other slice count: keep all, s01 resamples
            elif sn == a.pre: man.append(dict(series=sn + 'lo', idx=i, file=rel))                       # rest of the leg, for context
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, 'w', encoding='utf-8') as fh: json.dump(man, fh, indent=0)
    print(f'Wrote {len(man)} slice entries to {a.out_json}')


if __name__ == '__main__': main()
