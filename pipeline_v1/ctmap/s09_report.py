"""Stage 9: outputs for review: skin ruler map (PNG), offline 3D planner page (HTML, Three.js r147 embedded), the
top-ranked peroneal candidates and the perforators that stay with the donor site.

Ranking orders candidates by image continuity only. It is not a clinical recommendation."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from flaptrace_common import __version__, jload, jdump
HERE = os.path.dirname(os.path.abspath(__file__))
COL = dict(POP='#e5484d', ATA='#8e5cf0', PTA='#1fb28a', PER='#f0922b')


def rank_candidates(P, h0, h1, n=3):
    """Up to n best-scoring grade A peroneal candidates inside the harvest zone (cm below the fibular head), proximal first."""
    per = sorted([c for c in P if c['src'] == 'PER' and c['grade'] == 'A' and h0 <= c['dist_fh_mm'] / 10 <= h1], key=lambda c: c['score'])[:n]
    return sorted(per, key=lambda c: c['dist_fh_mm'])


def run(cfg, out):
    PJ = jload(f'{out}/perfs.json'); P = PJ['perfs']; KH, KL, dz = PJ['KH'], PJ['KL'], PJ['dz']
    fib_cm = (KL - KH) * dz / 10; keep_cm = cfg.get('osteotomy_margin_cm', 6.0); h0, h1 = keep_cm, fib_cm - keep_cm
    side = cfg.get('side', 'right').capitalize(); tag = ' (synthetic phantom)' if cfg.get('synthetic') else ''
    # ---- ruler map
    fig, ax = plt.subplots(figsize=(7.5, 11), dpi=150)
    ax.axhspan(h0, h1, color='#fdf3d0', alpha=.6, zorder=0); ax.text(-88, h0 + .012 * fib_cm, f'fibula harvest zone ({keep_cm:g} cm kept each end)', fontsize=9, color='#7a5a00')
    ax.axvline(0, color='k', ls='--', lw=1)
    for c in P:
        if c['grade'] == 'C' and c['src'] != 'PER': continue
        x, y = c['off_post_mm'], c['dist_fh_mm'] / 10
        if abs(x) > 90: continue
        s, a = {'A': (110, 1), 'B': (40, 1), 'C': (18, .55)}[c['grade']]
        ax.scatter(x, y, s=s, c=COL[c['src']], alpha=a, edgecolors='k' if c['grade'] == 'A' else 'none', linewidths=1.2, zorder=3)
        ax.annotate(str(c['id']), (x, y), xytext=(6, -3), textcoords='offset points', fontsize=9)
    ax.set_xlim(-90, 90); ax.set_ylim(fib_cm, 0); ax.set_xticks(range(-90, 91, 10)); ax.set_yticks(range(0, int(fib_cm) + 1, 2)); ax.grid(alpha=.3)
    ax.set_xlabel('Offset along skin from fibula line (mm)   anterior ← 0 → posterior', fontsize=11); ax.set_ylabel('Distance below fibular head tip (cm)', fontsize=11)
    ax.set_title(f'FlapTrace | {side} calf{tag}: fascial exit candidates on the unrolled skin\nResearch prototype, not for clinical use. Check source slices and Doppler.', fontsize=10.5)
    h = [Line2D([], [], marker='o', ls='', color=COL[k], label=l) for k, l in (('POP', 'Popliteal/TP'), ('ATA', 'ATA bundle'), ('PTA', 'PTA bundle'), ('PER', 'Peroneal bundle'))]
    h += [Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=10, label='grade A'), Line2D([], [], marker='o', ls='', color='gray', label='grade B'),
          Line2D([], [], marker='o', ls='', color='lightgray', ms=5, label='grade C (peroneal only)')]
    ax.legend(handles=h, loc='lower right', fontsize=8, framealpha=.9); fig.tight_layout(); fig.savefig(f'{out}/perforator_ruler_map.png'); plt.close(fig)
    # ---- top-ranked candidates
    per = rank_candidates(P, h0, h1)
    rec = [dict(id=c['id'], t=f'Candidate {i + 1}, {c["dist_fh_mm"] / 10:.1f} cm below the fibular head', d=f'Joins the peroneal vessels {c["join_fh_cm"]} cm below the fibular head. '
                f'Subfascial path {c["len_mm"]:.0f} mm, vessel fraction {c["frac"]:.2f}, longest gap {c["gap_mm"]} mm. Ranked by software; check the source slices and Doppler.') for i, c in enumerate(per)]
    # ---- donor-site reserve: perforators whose source is not the peroneal artery (kept after fibula harvest)
    zone = [c for c in P if h0 <= c['dist_fh_mm'] / 10 <= h1]
    reserve = {s: {g: sum(1 for c in zone if c['src'] == s and c['grade'] == g) for g in 'AB'} for s in ('ATA', 'PTA', 'POP')}
    above_tp = [c['id'] for c in P if c['src'] == 'POP' and c['grade'] in 'AB']
    # ---- planner page
    def text(p):
        with open(p, encoding='utf-8') as fh: return fh.read()
    title = f'FlapTrace — {side} Fibula Osteocutaneous Flap 3D Planner (Research Prototype)' + (' — Synthetic Phantom' if cfg.get('synthetic') else '')
    html = text(f'{HERE}/web/template.html').replace('/*TITLE*/', title).replace('/*REC*/[]', json.dumps(rec, ensure_ascii=False).replace('</', '<\\/'), 1)
    html = html.replace('/*LIBS*/', text(f'{HERE}/web/libs_three_r147.html'), 1).replace('/*DATA*/', text(f'{out}/data.json').replace('</', '<\\/'), 1)
    with open(f'{out}/fibula_planner.html', 'w', encoding='utf-8') as fh: fh.write(html)
    log = dict(flaptrace=__version__, fib_len_cm=round(fib_cm, 1), harvest_zone_cm=[round(h0, 1), round(h1, 1)], top_ranked_candidates=[dict(id=c['id'], dist_cm=round(c['dist_fh_mm'] / 10, 1), off_mm=c['off_post_mm'],
               join_cm=c['join_fh_cm'], grade=c['grade']) for c in per], reserve_in_zone_AB=reserve, popliteal_origin_AB=above_tp, html_MB=round(len(html) / 1e6, 1))
    jdump(log, f'{out}/s09_log.json', indent=1, ensure_ascii=False); return log
