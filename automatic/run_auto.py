"""FlapTrace, automatic fibula mode: DICOM folder in, planner web page out.   python run_auto.py DICOM_FOLDER OUTPUT_FOLDER [left|right]"""
import importlib, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE] + [p for p in (os.path.join(HERE, 'ctmap'), os.path.join(HERE, 'pipeline_v1', 'ctmap'), os.path.join(HERE, '..', 'pipeline_v1', 'ctmap')) if os.path.isdir(p)]
from auto_setup import SetupError, check_geometry, find_series, find_legs, manifest
STAGES = ['s03_vessel', 's04_trunks', 's05_fibula', 's06_perforators', 's07_territories', 's08_model', 's09_report']


def run_leg(root, P, leg, out, say=print):
    from flaptrace_common import jdump; import auto_vessels as AV
    check_geometry(root, P, leg); os.makedirs(out, exist_ok=True); jdump(manifest(P, leg), f'{out}/manifest.json'); log = dict(leg=leg, series={k: v and dict(slices=v['n'], spacing_mm=round(v['dz'], 3), pixel_mm=round(v['px'], 3)) for k, v in P.items()}); t0 = time.time()
    cfg = dict(case_id=leg['side'] + '_calf', dicom_root=os.path.abspath(root), manifest='manifest.json', series=dict(pre='pre', cta='cta', late='late', pre_lowres='prelo'), slice_index_range=[leg['i0'], leg['i1']], crop_yx=leg['crop'],
               lowres_step=2, side=leg['side'], leg=leg, _path=os.path.abspath(f'{out}/case.json'))
    stage = lambda s: importlib.import_module(s).run(cfg, out)
    try:
        say('reading images'); stage('s01_load'); AV.motion(out, log); say('separating skin, bone and muscle'); log['residual_vox'] = {k: v for k, v in stage('s02_masks')['residual_zyx_vox'].items() if P[k]}; AV.quality(out, log); say('finding the five vessels'); AV.find(cfg, out, log)
        jdump({k: v for k, v in cfg.items() if k != '_path'}, f'{out}/case.json', indent=1); AV.picture(out, cfg, log['veins_unclear'])
        for s, m in zip(STAGES, ('enhancing vessels', 'tracing main vessels', 'identifying the fibula', 'finding perforators', 'assigning source vessels', 'building the 3D model', 'writing the web page')):
            say(m); log[s] = stage(s)
            if s == 's04_trunks': AV.drop_unclear(out, cfg, log)
            if s == 's05_fibula': log[s] = AV.head(out, log)
    finally: log['seconds'] = round(time.time() - t0, 1); jdump(log, f'{out}/auto_log.json', indent=1, ensure_ascii=False)
    return log


if __name__ == '__main__':
    P = find_series(sys.argv[1])[0]
    L = {}
    for leg in find_legs(sys.argv[1], P):
        if len(sys.argv) > 3 and leg['side'] != sys.argv[3]: continue
        try: L = run_leg(sys.argv[1], P, leg, os.path.join(sys.argv[2], leg['side']), lambda m: print(leg['side'], m, flush=True)); print({k: L[k] for k in ('checks', 'joins_k', 'levels', 'veins', 'veins_unclear', 'trunk_seeds', 'motion_mm', 's04_trunks', 's05_fibula', 's06_perforators', 's09_report', 'seconds')})
        except SetupError as e: print('STOP', leg['side'], e)
    try: import resource; print('peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
    except ImportError: pass
