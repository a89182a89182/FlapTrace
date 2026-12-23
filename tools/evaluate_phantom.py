"""Compare a pipeline_v1 result with the phantom's known perforators.

    python tools/evaluate_phantom.py PHANTOM_DIR OUT_DIR [--json result.json]

Matching is one to one, nearest first, within 8 mm on the unrolled skin (u: mm below the fibular head, v: mm of skin arc
from the fibula line). Any grade can match; candidates left over are false positives.
SPDX-License-Identifier: GPL-3.0-only
"""
import argparse, json, os
import numpy as np
MATCH_MM = 8.0


def load(p):
    with open(p, encoding='utf-8') as fh: return json.load(fh)


def evaluate(phantom, out):
    G = load(f'{phantom}/ground_truth.json'); P = load(f'{out}/perfs.json')['perfs']; T = G['perforators']; used, hit = set(), {}
    D = sorted((float(np.hypot(c['dist_fh_mm'] - t['u'], c['off_post_mm'] - t['v'])), i, j) for i, t in enumerate(T) for j, c in enumerate(P))
    for d, i, j in D:
        if d <= MATCH_MM and i not in hit and j not in used: hit[i] = (d, j); used.add(j)
    rows = []
    for i, t in enumerate(T):
        r = dict(name=t['name'], diameter=t['diameter'], source=t['source'], true_u=t['u'], true_v=t['v'], detected=i in hit)
        if i in hit: d, j = hit[i]; c = P[j]; r.update(id=c['id'], grade=c['grade'], found_source=c['src'], u=c['dist_fh_mm'], v=c['off_post_mm'], error_mm=round(d, 1))
        rows.append(r)
    extra = [P[j]['grade'] for j in range(len(P)) if j not in used]; L = load(f'{out}/s05_log.json'); dz = load(f'{out}/geometry.json')['cta']['dz']
    return dict(perforators=rows, false_positives={g: extra.count(g) for g in 'ABC'}, candidates=len(P), fibula_length_mm=round((L['KL'] - L['KH']) * dz, 1), true_fibula_length_mm=G['fibula_length'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('phantom'); ap.add_argument('out'); ap.add_argument('--json'); a = ap.parse_args()
    R = evaluate(a.phantom, a.out); print(f"{'':4}{'diam':>6}{'source':>8}{'true u, v':>13}{'found u, v':>16}{'error':>8}  grade")
    for r in R['perforators']:
        print(f"{r['name']:4}{r['diameter']:6.2f}{r['source']:>8}{r['true_u']:7.0f},{r['true_v']:4.0f}  " + (f"{r['u']:8.1f},{r['v']:5.1f}{r['error_mm']:6.1f} mm    {r['grade']} ({r['found_source']})" if r['detected'] else '   not detected'))
    print('False positives by grade:', R['false_positives'], f"| fibula length {R['fibula_length_mm']} mm (true {R['true_fibula_length_mm']:g} mm)")
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as fh: json.dump(R, fh, indent=1)
