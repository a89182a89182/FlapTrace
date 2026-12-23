"""Stage 7: vessel territories for the 3D model. Every vessel voxel below the skin is assigned to the
trunk (POP/TP, ATA, PTA, PER) it reaches at lowest path cost; vessels reaching none are label 5 (other/superficial)."""
import gc, numpy as np, scipy.ndimage as ndi
from skimage.graph import MCP_Geometric
from skimage.filters import apply_hysteresis_threshold
from flaptrace_common import jload, jdump, Grid, path_cost
NAMES = ['', 'POP', 'ATA', 'PTA', 'PER']
def run(cfg, out):
    g = jload(f'{out}/geometry.json'); px = g['px']; dz = round(g['cta']['dz'], 3); sp = (dz, px, px); G = Grid(px, dz)
    l4 = jload(f'{out}/s04_log.json'); l5 = jload(f'{out}/s05_log.json'); tr = jload(f'{out}/trunks.json')
    kA, kP = l4['k_ATA_split'], l4['k_PER_split']; kfirst = min(kA, kP)
    Wf = np.load(f'{out}/W.npy', mmap_mode='r'); K = Wf.shape[0]
    K0, K1 = max(l5['KH'] - G.k(20), 0), min(l5['KL'] + G.k(15), K)
    W = np.array(Wf[K0:K1]); body = np.load(f'{out}/body.npy')[K0:K1]; deep = np.load(f'{out}/deep.npy')[K0:K1]; bone = np.load(f'{out}/bone.npy')[K0:K1]
    src = np.zeros(W.shape, np.uint8)
    for n in ('ATA', 'PTA', 'PER'):
        for k, y, x, *_ in tr[n]:
            if not K0 <= k < K1: continue
            pop = k < kfirst or (n == 'ATA' and k < kA) or (n != 'ATA' and k < kP)
            src[k - K0, y, x] = 1 if pop else NAMES.index(n)
    skin_in = ndi.binary_erosion(body, structure=np.ones((1, 3, 3)), iterations=G.n(2))
    deep_d = ndi.binary_dilation(deep, structure=np.ones((1, 3, 3))) & skin_in
    supv = np.zeros(W.shape, bool)
    for n in ('GSV', 'SSV'):
        for k, y, x, *_ in tr[n]:
            if K0 <= k < K1: supv[k - K0, y, x] = True
    supv = ndi.binary_dilation(supv, structure=np.ones((1, 3, 3)), iterations=G.n(4))
    Vd = apply_hysteresis_threshold(np.where(skin_in & ~bone, W, 0), 3.5, 9)
    cost = np.where(Vd & deep_d & ~supv, 0.02 + path_cost(W), np.inf).astype(np.float32)
    del W, body, deep, bone; gc.collect()
    best = np.full(cost.shape, np.inf, np.float32); lab = np.zeros(cost.shape, np.uint8); seeds = {}
    for s in (1, 2, 3, 4):
        st = [tuple(i) for i in np.argwhere(ndi.binary_dilation(src == s, structure=np.ones((1, 3, 3)), iterations=G.n(2)) & np.isfinite(cost))]
        seeds[NAMES[s]] = len(st)
        if not st: continue
        c, _ = MCP_Geometric(cost, sampling=sp, fully_connected=True).find_costs(st); c = c.astype(np.float32)
        u = c < best; lab[u] = s; best[u] = c[u]; del c; gc.collect()
    lab[Vd & (lab == 0)] = 5
    full = np.zeros((K,) + lab.shape[1:], np.uint8); full[K0:K1] = lab; np.save(f'{out}/terr.npy', full)
    log = dict(K0=K0, K1=K1, seeds=seeds, voxels={n: int((lab == i).sum()) for i, n in enumerate(['', 'POP', 'ATA', 'PTA', 'PER', 'other']) if i})
    jdump(log, f'{out}/s07_log.json', indent=1); return log
