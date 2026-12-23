"""FlapTrace, fibula osteocutaneous mode: run the whole pipeline for one case.

    python run_all.py CASE.json OUTDIR

Writes timing.json (wall-clock seconds per stage) into OUTDIR. No manual step between DICOM and the planner page.
SPDX-License-Identifier: GPL-3.0-only
"""
import sys, os, time, platform, importlib
STAGES = ['s01_load', 's02_masks', 's03_vessel', 's04_trunks', 's05_fibula', 's06_perforators', 's07_territories', 's08_model', 's09_report']


def main(case, out):
    from flaptrace_common import __version__, jload, jdump
    os.makedirs(out, exist_ok=True); cfg = jload(case); cfg['_path'] = os.path.abspath(case)
    T = dict(flaptrace=__version__, case=os.path.basename(case), platform=f'{platform.system()} {platform.machine()}', python=platform.python_version(),
             cpu_count=os.cpu_count(), started=time.strftime('%Y-%m-%d %H:%M:%S'), stages={})
    t0 = time.perf_counter()
    for s in STAGES:
        t = time.perf_counter(); importlib.import_module(s).run(cfg, out); T['stages'][s] = round(time.perf_counter() - t, 1)
        print(f'{s}: {T["stages"][s]} s', flush=True)
    T['total_s'] = round(time.perf_counter() - t0, 1); jdump(T, f'{out}/timing.json', indent=1); print('total', T['total_s'], 's')


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
