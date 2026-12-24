"""FlapTrace desktop window: choose a DICOM folder or disc, everything else is automatic, the result opens as a web page.
Nothing leaves this computer: the program makes no network connection. SPDX-License-Identifier: GPL-3.0-only"""
import html, json, os, queue, shutil, sys, threading, time, traceback, webbrowser
if sys.stdout is None: sys.stdout = sys.stderr = open(os.devnull, 'w', encoding='utf-8', errors='replace')
elif hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import run_auto as RA
from auto_setup import SetupError, find_series, find_legs
RESULTS = os.path.join(os.path.expanduser('~'), 'FlapTrace_results')                         # not Documents: that folder is often synchronised to a cloud drive
KEEP = ('fibula_planner.html', 'perforator_table.csv', 'perforator_ruler_map.png', 'auto_check.png', 'auto_log.json', 'case.json')
SIDE = dict(right='Right calf', left='Left calf')
RESIDUAL_WARN = 0.3                                                                         # voxel, largest axis


def residual_note(L):
    """Shift that a second measurement still finds after the phases were aligned. A consistency check, not proof of alignment."""
    R = {k: max(abs(x) for x in v) for k, v in L.get('residual_vox', {}).items()}; nm = dict(cta='arterial phase', late='delayed phase'); big = [nm[k] for k in R if R[k] > RESIDUAL_WARN]
    t = f'<p class="note">Shift that remains after the scan phases were aligned, measured again (largest direction): {", ".join(f"{nm[k]} {R[k]:.1f} voxel" for k in R)}. A small number does not prove alignment. Please confirm on the slices.</p>'
    return t + (f'<p class="warn"><b>Warning: {" and ".join(big)}: the remaining shift is over {RESIDUAL_WARN} voxel. The phases may not be aligned, and perforator positions and grades may be wrong.</b></p>' if big else '')


def page(out, rows):
    e = html.escape; h = ['<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>FlapTrace result</title><style>body{font:16px/1.6 "Microsoft JhengHei","Microsoft YaHei",sans-serif;max-width:920px;margin:28px auto;padding:0 16px;color:#1c2430}'
         'h1{font-size:24px}section{border:1px solid #d5dbe3;border-radius:10px;padding:16px 20px;margin:18px 0}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #e3e7ec;padding:6px 8px;text-align:left}.go{display:inline-block;background:#1559c0;color:#fff;padding:10px 18px;border-radius:8px;text-decoration:none;margin:10px 0}'
         '.stop{background:#fff1f0;border-color:#e3a29d}.note{color:#5a6675;font-size:14px}.warn{background:#fff6e0;border:1px solid #e0b252;border-radius:8px;padding:8px 12px}img{max-width:420px;width:100%;border-radius:8px}</style><h1>FlapTrace: fibula flap perforators</h1><p class="note">For research only. Not clinically validated. Confirm every position on the original images and with Doppler. Images are processed on this computer only.</p>']
    for r in rows:
        if 'error' in r: h.append(f'<section class="stop"><h2>{e(r["name"])}: no result</h2><p>{e(r["error"])}</p></section>'); continue
        L, s = r['log'], r['side']; S9 = L['s09_report']; T = S9['top_ranked_candidates']
        h.append(f'<section><h2>{e(r["name"])}</h2><p>Fibula length {S9["fib_len_cm"]} cm. Harvest zone: {S9["harvest_zone_cm"][0]} to {S9["harvest_zone_cm"][1]} cm below the fibular head.</p>' + residual_note(L))
        if T: h.append('<table><tr><th>Candidate</th><th>Below fibular head</th><th>From fibula line</th><th>Grade</th></tr>' + ''.join(f'<tr><td>#{c["id"]}</td><td>{c["dist_cm"]} cm</td><td>{"posterior" if c["off_mm"] >= 0 else "anterior"} {abs(c["off_mm"])} mm</td><td>{c["grade"]}</td></tr>' for c in T) + '</table>')
        else: h.append('<p>No grade A (continuous on the images) peroneal perforator was found in the harvest zone. This does not mean there is none. See the grade B and C candidates in the 3D planner.</p>')
        unc = ''.join(f'{dict(GSV="Great saphenous vein", SSV="Small saphenous vein")[n]} not clearly enhanced and not marked. ' for n in L.get('veins_unclear', ()))
        h.append(f'<p><a class="go" href="{s}/fibula_planner.html">Open the 3D planner</a></p><p><b>Please check: are the vessels labelled correctly?</b> (ATA anterior tibial, PTA posterior tibial, PER peroneal, GSV great saphenous vein, SSV small saphenous vein)</p><img src="{s}/auto_check.png" alt="Automatic labelling check"><p class="note">If ATA, PTA or PER is labelled wrongly, do not use the result for this side. The two veins are used only for exclusion and their positions are approximate. {unc}</p><p class="note"><a href="{s}/perforator_table.csv">All candidates (table)</a> &nbsp; <a href="{s}/perforator_ruler_map.png">Skin map</a></p></section>')
    with open(f'{out}/index.html', 'w', encoding='utf-8') as f: f.write('\n'.join(h))


def process(root, say):
    """Whole job. Returns the path of index.html."""
    out = os.path.join(RESULTS, time.strftime('%Y%m%d_%H%M%S')); os.makedirs(out); say('Identifying the scan phases…'); rows = []; sets = find_series(root); jobs = {}; err = None
    for P in sets:                                                                          # several arterial series (whole leg, one leg): finest one per side
        try:
            for a in find_legs(root, P): jobs.setdefault(a['side'], (P, a))
        except SetupError as x: err = x
    if not jobs: raise err
    for i, (side, (P, a)) in enumerate(jobs.items()):
        nm = SIDE[side]; d = f'{out}/{side}'
        try: rows.append(dict(name=nm, side=side, log=RA.run_leg(root, P, a, d, lambda m: say(f'{nm} ({i + 1}/{len(jobs)}): {m}…'))))
        except SetupError as x: rows.append(dict(name=nm, error=str(x)))
        except Exception as x:
            with open(f'{out}/error_{side}.txt', 'w', encoding='utf-8') as f: f.write(traceback.format_exc())
            rows.append(dict(name=nm, error=f'The run stopped ({type(x).__name__}). Details are in error_{side}.txt.'))
        for f in os.listdir(d) if os.path.isdir(d) else ():                                 # working volumes, several GB, all written by this run
            if f not in KEEP: os.remove(f'{d}/{f}')
    page(out, rows); return f'{out}/index.html'


def disc():
    if os.name != 'nt': return None
    import ctypes
    ctypes.windll.kernel32.SetErrorMode(1)
    for c in 'DEFGHIJKLMNOPQRSTUVWXYZ':
        if ctypes.windll.kernel32.GetDriveTypeW(f'{c}:\\') == 5 and os.path.exists(f'{c}:\\DICOMDIR'): return f'{c}:\\'


def main(root=None, hidden=False):
    import tkinter as tk; from tkinter import filedialog, ttk
    w = tk.Tk(); w.title('FlapTrace'); w.geometry('560x300'); hidden and w.withdraw(); F = ('Microsoft JhengHei', 12); q = queue.Queue(); t0 = [None]
    tk.Label(w, text='FlapTrace: fibula flap perforators', font=('Microsoft JhengHei', 18, 'bold')).pack(pady=(22, 4)); tk.Label(w, text='Choose a DICOM folder. The result page opens by itself.\nImages do not leave this computer.', font=F).pack()
    b = tk.Frame(w); b.pack(pady=14); st = tk.Label(w, text='', font=F, wraplength=520); st.pack(); bar = ttk.Progressbar(w, mode='indeterminate', length=440)

    def go(root):
        if not root: return
        for c in b.winfo_children(): c.config(state='disabled')
        bar.pack(pady=8); bar.start(15); t0[0] = time.time()

        def work():
            try: q.put(('done', process(root, lambda m: q.put(('say', m)))))
            except SetupError as x: q.put(('stop', str(x)))
            except Exception as x: q.put(('stop', f'Program error: {type(x).__name__}: {x}'))
        threading.Thread(target=work, daemon=True).start()
    d = disc()
    if d: tk.Button(b, text=f'Start (disc {d})', font=F, command=lambda: go(d)).pack(side='left', padx=6)
    tk.Button(b, text='Choose folder…', font=F, command=lambda: go(filedialog.askdirectory(title='Choose the DICOM folder'))).pack(side='left', padx=6)
    msg = ['']

    def poll():
        while not q.empty():
            k, v = q.get()
            if k == 'say': msg[0] = v
            else:
                t0[0] = None; bar.stop(); bar.pack_forget(); [c.config(state='normal') for c in b.winfo_children()]; st.config(text='Finished. The result page is open.\n' + os.path.dirname(v) if k == 'done' else 'No result. ' + v)
                if hidden: print(st.cget('text')); w.after(100, w.destroy)
                elif k == 'done': webbrowser.open('file:///' + v.replace('\\', '/'))
        if t0[0]: s = int(time.time() - t0[0]); st.config(text=f'{msg[0]}\nElapsed: {s // 60} min {s % 60:02d} s')
        w.after(300, poll)
    poll()
    if root: w.after(200, lambda: go(root))
    w.mainloop()


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--headless':                                   # used for testing: no window, no browser
        p = process(sys.argv[2], lambda m: print(m, flush=True)); print(p)
    elif len(sys.argv) > 2 and sys.argv[1] == '--hidden-window': main(sys.argv[2], True)
    else: main(sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else None)
