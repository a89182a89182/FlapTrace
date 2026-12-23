"""Generate a synthetic triphasic calf CTA as DICOM. Pure mathematics: no patient data of any kind goes in.

    python tools/generate_synthetic_phantom.py OUTDIR [--px 0.65 --dz 0.8 --slices 220] [--thick-pre 5]

Writes OUTDIR/dicom/{pre,cta,late}/*.dcm, OUTDIR/ground_truth.json and OUTDIR/phantom_case.json. The scene is a right
calf: skin, subcutaneous fat (-95 HU), deep fascia, muscle (+50 HU), tibia and fibula with an 850 HU cortex, popliteal,
anterior tibial, posterior tibial and peroneal arteries, great and small saphenous veins, and five perforators of known
diameter. Each contrast phase is displaced by a known subvoxel shift, so registration is exercised too.
The same arguments always give the same files.

--thick-pre T also averages the noncontrast phase into T-mm slices on a coarser matrix, to test resampling.
SPDX-License-Identifier: GPL-3.0-only
"""
import argparse, json, os
import numpy as np, scipy.ndimage as ndi
from scipy.special import erfc
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid

# ---------------------------------------------------------------- scene, in mm. x: patient left (+), y: posterior (+), z: caudal (+)
Z_HEAD, Z_MALL = 12.0, 164.0                                   # fibular head tip, lateral malleolus tip
FIB_DIR = np.array([-0.50, 0.23]); TIB_DIR = np.array([0.24, -0.28])
FAT_MM, SKIN_MM = 8.0, 1.4                                     # subcutaneous fat, skin
FWHM_XY, FWHM_Z = 0.8, 1.0                                     # assumed scanner point spread
HU = dict(air=-1000, skin=20, fat=-95, muscle=50, fascia=60, cortex=850, marrow=80)
BLOOD = dict(pre=dict(artery=45, vein=45), cta=dict(artery=280, vein=130), late=dict(artery=95, vein=150))
TISSUE_UPTAKE = dict(pre=0, cta=3, late=9)                     # muscle enhancement, HU
SHIFT = dict(pre=(0, 0, 0), cta=(0.45, -0.35, 0.0), late=(-0.65, 1.30, 0.8))      # patient motion between phases (x, y, z) mm
SERIES = dict(pre=101, cta=102, late=103)
# diameter mm, source, u at the fascial exit (mm below the head tip), v (mm of skin arc from the fibula line, + posterior), u at origin
PERFS = [dict(name='P1', d=1.2, src='PER', u=36, v=20, u0=27), dict(name='P2', d=1.0, src='PER', u=54, v=28, u0=44),
         dict(name='P3', d=0.8, src='PER', u=72, v=15, u0=62), dict(name='P4', d=0.6, src='PTA', u=90, v=80, u0=81),
         dict(name='P5', d=0.45, src='PER', u=108, v=24, u0=98)]


def leg_radius(z): return np.interp(z, [0, 45, 90, 176, 400], [49, 52, 48, 37, 37])


def smooth(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def trunk_xy(name, z):
    """Centreline of a named vessel at depth z. The three trunks leave the popliteal artery in turn."""
    z = np.asarray(z, float); R = leg_radius(z); pop = np.stack([-0.04 * R, 0.16 * R], -1)
    own = dict(POP=(-0.04, 0.16), ATA=(-0.18, -0.24), PTA=(0.16, 0.26), PER=(-0.26, 0.31))
    start = dict(POP=0, ATA=20.0, PTA=30.0, PER=30.0)
    if name in own: t = smooth((z - start[name]) / 30)[..., None]; return pop * (1 - t) + np.stack([own[name][0] * R, own[name][1] * R], -1) * t
    a = dict(GSV=np.deg2rad(-20), SSV=np.deg2rad(95))[name]; r = R - SKIN_MM - 0.5 * FAT_MM
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


RADIUS = dict(POP=2.4, ATA=1.3, PTA=1.5, PER=1.5, GSV=1.6, SSV=1.4)
FIB_ANGLE = float(np.arctan2(FIB_DIR[1], FIB_DIR[0]))


def perforator_points(p, ds=0.1):
    """Densely sampled centreline: trunk -> deep fascia (true exit) -> subcutaneous fat, ending below the skin."""
    z0, z1 = Z_HEAD + p['u0'], Z_HEAD + p['u']; R = float(leg_radius(z1)); a = FIB_ANGLE - p['v'] / R       # right leg: posterior is the -angle direction here
    e = np.array([np.cos(a), np.sin(a)]); A = np.r_[trunk_xy(p['src'], z0), z0]; B = np.r_[e * (R - SKIN_MM - FAT_MM), z1]
    C = np.r_[e * (R - SKIN_MM - 2.0), z1 + 4.0]
    n = int(np.linalg.norm(B - A) / ds) + 1; t = np.linspace(0, 1, n)[:, None]; perp = np.array([-e[1], e[0], 0.0])
    deep = A + (B - A) * t + 1.5 * np.sin(np.pi * t) ** 2 * perp
    m = int(np.linalg.norm(C - B) / ds) + 1; sub = B + (C - B) * np.linspace(0, 1, m)[1:, None]
    return deep, sub


def add_tube(occ, pts, d, grid, ds=0.1):
    """Add the point-spread-blurred volume fraction of a thin tube (diameter d) to `occ`."""
    x, y, z, px, dz = grid; s2 = (FWHM_XY / 2.355) ** 2 + d * d / 16; q2 = (FWHM_Z / 2.355) ** 2 + d * d / 16
    amp = np.pi * (d / 2) ** 2 * ds / ((2 * np.pi) ** 1.5 * s2 * np.sqrt(q2)); ry, rz = int(np.ceil(4 * np.sqrt(s2) / px)), int(np.ceil(4 * np.sqrt(q2) / dz))
    for X, Y, Z in pts:
        i, j, k = int(round((X - x[0]) / px)), int(round((Y - y[0]) / px)), int(round((Z - z[0]) / dz))
        a = [slice(max(c - r, 0), c + r + 1) for c, r in ((k, rz), (j, ry), (i, ry))]
        if min(k + rz, j + ry, i + ry) < 0: continue
        occ[tuple(a)] += (amp * np.exp(-(z[a[0]] - Z) ** 2 / (2 * q2))[:, None, None] * np.exp(-(y[a[1]] - Y) ** 2 / (2 * s2))[None, :, None]
                          * np.exp(-(x[a[2]] - X) ** 2 / (2 * s2))[None, None, :]).astype(np.float32)


NOISE_CORR_MM = (0.48, 0.39, 0.39)                              # correlation length (sigma, z y x) of soft-tissue-kernel noise


def correlated_noise(shape, sd, rng, blur):
    n = ndi.gaussian_filter(rng.standard_normal(shape, dtype=np.float32), blur); return n * (sd / n.std())


def render(phase, px, dz, n, N, noise_sd=12.0, seed=20261222, perforators=True, shift=True):
    """HU volume (n slices, N x N pixels) of one phase."""
    sx, sy, sz = SHIFT[phase] if shift else (0, 0, 0); s = FWHM_XY / 2.355 * np.sqrt(2)
    x = (np.arange(N) - (N - 1) / 2) * px - sx; y = (np.arange(N) - (N - 1) / 2) * px - sy; z = np.arange(n) * dz - sz
    X, Y = np.meshgrid(x, y); r = np.hypot(X, Y); inside = lambda d, R: 0.5 * erfc((d - R) / s)        # soft edge = point spread
    vol = np.empty((n, N, N), np.float32); up = TISSUE_UPTAKE[phase]; b = BLOOD[phase]
    for k, zz in enumerate(z):
        R = float(leg_radius(zz)); rf = R - SKIN_MM - FAT_MM
        v = np.full((N, N), HU['air'], float); v += (HU['skin'] - v) * inside(r, R); v += (HU['fat'] - v) * inside(r, R - SKIN_MM)
        v += (HU['fascia'] - v) * inside(r, rf); v += (HU['muscle'] + up - v) * inside(r, rf - 0.8)
        # tibia: flares towards the plateau and the ankle; runs through the whole volume
        c = TIB_DIR * R; rt = np.interp(zz, [0, 30, 60, 140, 176], [17, 13, 11, 10, 13]); d = np.hypot(X - c[0], Y - c[1])
        v += (HU['cortex'] - v) * inside(d, rt); v += (HU['marrow'] - v) * inside(d, rt - 4)
        # fibula: rounded head and malleolus with tips at Z_HEAD and Z_MALL
        if Z_HEAD - 1.5 < zz < Z_MALL + 1.5:
            c = FIB_DIR * R; body = np.interp(zz, [Z_HEAD, Z_HEAD + 16, Z_HEAD + 30, Z_MALL - 35, Z_MALL - 14, Z_MALL], [9.0, 8.5, 5.5, 5.5, 8.5, 8.5])
            cap = min(zz - Z_HEAD, Z_MALL - zz); rb = body * np.sqrt(np.clip(cap / 6, 0, 1) * (2 - np.clip(cap / 6, 0, 1))); d = np.hypot(X - c[0], Y - c[1])
            if rb > 0: v += (HU['cortex'] - v) * inside(d, rb); v += (HU['marrow'] - v) * inside(d, max(rb - 2.6, 0)) * (rb > 3.2)
        for nm, rad in RADIUS.items():
            if nm == 'POP' and zz > 45: continue
            c = trunk_xy(nm, zz); v += (b['vein' if nm in ('GSV', 'SSV') else 'artery'] - v) * inside(np.hypot(X - c[0], Y - c[1]), rad)
        vol[k] = v
    if perforators:
        occ = np.zeros_like(vol)
        for p in PERFS:
            deep, sub = perforator_points(p); add_tube(occ, np.concatenate([deep, sub]), p['d'], (x, y, z, px, dz))
        occ = np.minimum(occ, 1); vol += (b['artery'] - vol) * occ
    rng = np.random.default_rng([seed, SERIES[phase]]); noise = correlated_noise(vol.shape, noise_sd, rng, [m / v for m, v in zip(NOISE_CORR_MM, (dz, px, px))])
    texture = ndi.zoom(correlated_noise((n // 4 + 2, N // 8 + 2, N // 8 + 2), 3.0, rng, 0.6), (4, 8, 8), order=1)[:n, :N, :N]        # slow 3 HU drift in soft tissue
    return vol + noise + np.where(vol > -300, texture, 0)


def write_series(vol, folder, number, desc, px, dz, z0, org):
    os.makedirs(folder, exist_ok=True); uid = lambda *a: generate_uid(prefix='2.25.', entropy_srcs=['FlapTrace synthetic calf phantom', *map(str, a)])
    a = np.clip(np.rint(vol), -1024, 3071).astype(np.int16) + 1024
    for k in range(len(a)):
        m = FileMetaDataset(); m.MediaStorageSOPClassUID = CTImageStorage; m.MediaStorageSOPInstanceUID = uid(number, k, vol.shape, px, dz); m.TransferSyntaxUID = ExplicitVRLittleEndian
        d = Dataset(); d.file_meta = m; d.SOPClassUID = CTImageStorage; d.SOPInstanceUID = m.MediaStorageSOPInstanceUID; d.StudyInstanceUID = uid('study'); d.SeriesInstanceUID = uid('series', number)
        d.FrameOfReferenceUID = uid('frame'); d.PatientName = 'SYNTHETIC^PHANTOM'; d.PatientID = 'FLAPTRACE-PHANTOM'; d.PatientBirthDate = ''; d.PatientSex = ''; d.StudyDate = ''; d.StudyTime = ''
        d.AccessionNumber = ''; d.ReferringPhysicianName = ''; d.StudyID = '1'; d.PatientIdentityRemoved = 'YES'; d.Modality = 'CT'; d.Manufacturer = 'Synthetic (mathematical phantom)'; d.SeriesDescription = desc
        d.ImageType = ['DERIVED', 'SECONDARY', 'AXIAL']; d.SeriesNumber = number; d.InstanceNumber = k + 1; d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.ImagePositionPatient = [round(org, 4), round(org, 4), round(z0 - k * dz, 4)]; d.PixelSpacing = [px, px]; d.SliceThickness = dz; d.KVP = None
        d.Rows, d.Columns = a.shape[1:]; d.SamplesPerPixel = 1; d.PhotometricInterpretation = 'MONOCHROME2'; d.BitsAllocated = 16; d.BitsStored = 12; d.HighBit = 11; d.PixelRepresentation = 0
        d.RescaleSlope = 1; d.RescaleIntercept = -1024; d.WindowCenter = 100; d.WindowWidth = 500; d.PixelData = a[k].astype('<u2').tobytes()
        d.save_as(os.path.join(folder, f'{k:04d}.dcm'), enforce_file_format=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('outdir')
    ap.add_argument('--px', type=float, default=0.65); ap.add_argument('--dz', type=float, default=0.8); ap.add_argument('--slices', type=int, default=220)
    ap.add_argument('--fov', type=float, default=124.8, help='field of view in mm'); ap.add_argument('--noise', type=float, default=12.0, help='noise SD in HU')
    ap.add_argument('--seed', type=int, default=20261222); ap.add_argument('--thick-pre', type=float, default=0, metavar='MM')
    a = ap.parse_args(); N = int(round(a.fov / a.px)); half = -(N - 1) / 2 * a.px; os.makedirs(a.outdir, exist_ok=True)
    for ph, desc in (('pre', 'Synthetic noncontrast'), ('cta', 'Synthetic arterial'), ('late', 'Synthetic delayed')):
        v = render(ph, a.px, a.dz, a.slices, N, a.noise, a.seed)
        if ph == 'pre' and a.thick_pre:
            m = int(round(a.thick_pre / a.dz)); n = a.slices // m; v = v[:n * m].reshape(n, m, N, N).mean(1); c = N // 2                   # thicker slices, 2 x 2 pixels
            v = v[:, :2 * c, :2 * c].reshape(n, c, 2, c, 2).mean((2, 4)); write_series(v, f'{a.outdir}/dicom/{ph}', SERIES[ph], desc, 2 * a.px, m * a.dz, -(m - 1) / 2 * a.dz, half + a.px / 2)
        else: write_series(v, f'{a.outdir}/dicom/{ph}', SERIES[ph], desc, a.px, a.dz, 0.0, half)
        print(f'{desc}: {v.shape}', flush=True)
    ks = int(round(82 / a.dz)); vox = lambda xy: [int(round((xy[1] - half) / a.px)), int(round((xy[0] - half) / a.px))]
    seeds = {n: vox(trunk_xy(n, ks * a.dz)) for n in ('ATA', 'PTA', 'PER', 'GSV', 'SSV')}
    case = dict(case_id='synthetic_calf_phantom', synthetic=True, dicom_root='dicom', manifest='manifest.json', series=dict(pre='101', cta='102', late='103', pre_lowres='101lo'),
                slice_index_range=[0, a.slices - 1], crop_yx=[0, N, 0, N], lowres_step=2, side='right', seed_slice_k=ks, trunk_seeds=seeds, osteotomy_margin_cm=3.0, paddle_mm=[60, 36],
                note='Synthetic phantom. Seeds are [row, column] on slice seed_slice_k, counted from the most cranial slice.')
    gt = dict(units='mm', fibular_head_z=Z_HEAD, malleolus_z=Z_MALL, fibula_length=Z_MALL - Z_HEAD, phase_shift_xyz=SHIFT, blood_HU=BLOOD, noise_sd=a.noise, psf_fwhm_xy_z=[FWHM_XY, FWHM_Z], pixel=a.px, slice=a.dz,
              perforators=[dict(name=p['name'], diameter=p['d'], source=p['src'], u=p['u'], v=p['v'], origin_u=p['u0'],
                                path_mm=round(float(np.linalg.norm(np.diff(perforator_points(p)[0], axis=0), axis=1).sum()), 1)) for p in PERFS])
    for f, o in (('phantom_case.json', case), ('ground_truth.json', gt)):
        with open(os.path.join(a.outdir, f), 'w', encoding='utf-8') as fh: json.dump(o, fh, indent=1)
    print('Wrote phantom to', a.outdir)


if __name__ == '__main__': main()
