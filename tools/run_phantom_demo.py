"""One-command demonstration without patient data.

    python tools/run_phantom_demo.py [--workdir phantom_demo] [--seeds N]

Generates the synthetic calf, builds the manifest, runs the whole pipeline twice, checks that both perforator tables are
byte-identical, and compares the result with the known truth. Then open WORKDIR/run1/fibula_planner.html in a browser.
--seeds N repeats the comparison on N further phantoms with other noise (seeds 1 to N) and summarises them by diameter.
SPDX-License-Identifier: GPL-3.0-only
"""
import argparse, hashlib, json, os, shutil, statistics, subprocess, sys, time
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def sha(p):
    with open(p, 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()


def py(*a, quiet=False): subprocess.run([sys.executable, *a], check=True, stdout=subprocess.DEVNULL if quiet else None)


def prepare(w, *opts, quiet=False):
    py(f'{ROOT}/tools/generate_synthetic_phantom.py', w, *opts, quiet=quiet)
    py(f'{ROOT}/tools/build_manifest.py', f'{w}/dicom', f'{w}/manifest.json', '--pre', '101', '--cta', '102', '--late', '103', quiet=quiet)


def seed_study(w, n):
    from evaluate_phantom import evaluate
    R = []
    for i in range(1, n + 1):
        d = f'{w}/seed{i:02d}'; prepare(d, '--seed', str(i), quiet=True); py(f'{ROOT}/pipeline_v1/ctmap/run_all.py', f'{d}/phantom_case.json', f'{d}/out', quiet=True); R.append(evaluate(d, f'{d}/out')); shutil.rmtree(d)
        print(f'seed {i}: errors', [p.get('error_mm') for p in R[-1]['perforators']], 'false positives', R[-1]['false_positives'], flush=True)
    S = []
    for k, p0 in enumerate(R[0]['perforators']):
        H = [r['perforators'][k] for r in R if r['perforators'][k]['detected']]; e = [h['error_mm'] for h in H]
        S.append(dict(name=p0['name'], diameter=p0['diameter'], detected=len(H), grade_A_or_B=sum(h['grade'] in 'AB' for h in H), correct_source=sum(h['found_source'] == p0['source'] for h in H), n=n,
                      mean_error_mm=round(statistics.mean(e), 1) if e else None, max_error_mm=max(e, default=None)))
    F = {g: [r['false_positives'][g] for r in R] for g in 'ABC'}; o = dict(seeds=n, by_diameter=S, false_positives_per_phantom={g: dict(mean=round(statistics.mean(v), 1), min=min(v), max=max(v)) for g, v in F.items()})
    with open(f'{w}/seed_study.json', 'w', encoding='utf-8') as fh: json.dump(dict(o, runs=R), fh, indent=1)
    print(json.dumps(o, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--workdir', default='phantom_demo'); ap.add_argument('--seeds', type=int, default=0)
    a = ap.parse_args(); w = os.path.abspath(a.workdir); t = time.perf_counter(); prepare(w)
    print(f'Phantom ready in {time.perf_counter() - t:.0f} s'); H, S = [], []
    for i in (1, 2):
        print(f'--- pipeline run {i}', flush=True); t = time.perf_counter(); py(f'{ROOT}/pipeline_v1/ctmap/run_all.py', f'{w}/phantom_case.json', f'{w}/run{i}'); S.append(round(time.perf_counter() - t, 1)); H.append(sha(f'{w}/run{i}/perforator_table.csv'))
    same = H[0] == H[1]; print(f'Run times {S} s'); print('SHA-256 run 1', H[0]); print('SHA-256 run 2', H[1]); print('Tables are byte-identical.' if same else 'TABLES DIFFER.', flush=True)
    py(f'{ROOT}/tools/evaluate_phantom.py', w, f'{w}/run1', '--json', f'{w}/evaluation.json')
    with open(f'{w}/repeat_runs.json', 'w', encoding='utf-8') as fh: json.dump(dict(seconds=S, sha256=H), fh, indent=1)
    if a.seeds: seed_study(w, a.seeds)
    print('Open', os.path.join(w, 'run1', 'fibula_planner.html')); sys.exit(0 if same else 1)


if __name__ == '__main__': main()
