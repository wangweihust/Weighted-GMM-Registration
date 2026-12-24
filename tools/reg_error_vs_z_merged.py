#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Precision and accuracy of x, y, z localization of ONE molecule versus its height z for several
registration errors, with the "merge first" processing used for SiLM data:

  1. FOV1 and FOV3 are mapped into the reference FOV (FOV2) with the transforms used for
     processing (bilinear interpolation) and the three images are summed;
  2. the summed spot is localized: Poisson maximum-likelihood fit of an integrated Gaussian
     (x, y, N, background, sigma_x, sigma_y free) in an 11 x 11 px ROI -> x, y and sigma;
  3. with x, y and sigma fixed, the amplitude of the spot is fitted in each FOV at the position
     mapped into that FOV (least squares, amplitude + constant background, 7 x 7 px) -> N_k;
  4. three-phase demodulation of N_1, N_2, N_3 -> z.

For every z (default 0-250 nm in 10 nm steps) the same molecule is imaged N times; only the
Poisson and read noise change. Registration error: the processing transforms of FOV1 and FOV3
are the true ones shifted by d in random directions (K direction pairs, the same at every z),
so TRE = d.

  precision = standard deviation over the N realizations (RMS over the K directions)
  accuracy  = |mean over the N realizations - true value| (RMS over the K directions)

  python tools/reg_error_vs_z_merged.py --device cuda --out results/reg_error_vs_z_merged
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.special import erf  # noqa: E402

from silmreg import simulation as S  # noqa: E402
from silmreg.localization import fit_gauss_mle  # noqa: E402
from silmreg.evaluation import photometry, fit_z, wrap  # noqa: E402

CROP = 32      # simulated patch per FOV (px)
ROI = 11       # localization ROI on the merged image (px)


def bilinear_gather(stack, qx, qy):
    """Sample stack (N, H, W) at the same fractional coordinates (qx, qy) (H, W) for every image."""
    H, W = stack.shape[1:]
    x0 = np.clip(np.floor(qx).astype(int), 0, W - 2); y0 = np.clip(np.floor(qy).astype(int), 0, H - 2)
    fx = np.clip(qx - x0, 0, 1); fy = np.clip(qy - y0, 0, 1)
    a = stack[:, y0, x0]; b = stack[:, y0, x0 + 1]; c = stack[:, y0 + 1, x0]; d = stack[:, y0 + 1, x0 + 1]
    return (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy).astype(np.float32)


def main():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8', errors='replace')
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--photons', type=float, default=1000.0, help='total photons of the molecule (3 FOVs)')
    ap.add_argument('--background', type=float, default=10.0, help='photons / px / FOV')
    ap.add_argument('--read-noise', type=float, default=1.5, help='e- rms')
    ap.add_argument('--m', type=float, default=0.9)
    ap.add_argument('--psf', type=float, default=1.25, help='PSF sigma (px)')
    ap.add_argument('--z', type=float, nargs=3, default=[0.0, 250.0, 10.0], help='start stop step (nm)')
    ap.add_argument('--d-list', type=float, nargs='+', default=[0.0, 2.0, 10.0, 20.0, 50.0, 100.0])
    ap.add_argument('--n', type=int, default=5000, help='noise realizations per z')
    ap.add_argument('--ndir', type=int, default=8, help='random offset-direction pairs per d')
    ap.add_argument('--seed', type=int, default=20261222)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'reg_error_vs_z_merged'))
    a = ap.parse_args()
    dev = a.device if (a.device.startswith('cuda') and torch.cuda.is_available()) else 'cpu'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    A_true = {0: S.random_truth(rng), 1: S.A_center(0, 0, 0, 0, 0), 2: S.random_truth(rng)}
    p_ref = np.array([[S.C + 0.3, S.C - 0.2]])
    pos = {k: (p_ref if k == S.REF else S.apply_A(A_true[k], p_ref))[0] for k in range(3)}
    org = {k: np.floor(pos[k]).astype(int) - CROP // 2 for k in range(3)}
    dirs = rng.uniform(0, 2 * np.pi, (a.ndir, 2))
    zs = np.arange(a.z[0], a.z[1] + 1e-9, a.z[2])
    frames = np.arange(a.n)
    # reference-crop pixel grid in full-image coordinates
    gy, gx = np.mgrid[0:CROP, 0:CROP]
    P_ref = np.c_[gx.ravel() + org[1][0], gy.ravel() + org[1][1]].astype(np.float64)
    c0 = np.round(pos[1] - org[1]).astype(int)                  # ROI centre in the reference crop
    h = ROI // 2
    rows = []
    t0 = time.time()
    print(f'device: {dev}', flush=True)
    for zi, z in enumerate(zs):
        stacks = {}
        for k in range(3):
            Nk = a.photons / 3 * (1 - a.m * math.cos(2 * math.pi * z / S.PERIOD_NM + S.PHIS[k]))
            px = pos[k] - org[k]
            xs = np.arange(CROP); r2 = a.psf * math.sqrt(2)
            ex = 0.5 * (erf((xs + 0.5 - px[0]) / r2) - erf((xs - 0.5 - px[0]) / r2))
            ey = 0.5 * (erf((xs + 0.5 - px[1]) / r2) - erf((xs - 0.5 - px[1]) / r2))
            mu = Nk * np.outer(ey, ex) + a.background
            stacks[k] = (rng.poisson(mu, (a.n, CROP, CROP)) +
                         rng.normal(0, a.read_noise, (a.n, CROP, CROP))).astype(np.float32)
        for d in a.d_list:
            nd = 1 if d == 0 else a.ndir
            bias = {ax: [] for ax in 'xyz'}; sd = {ax: [] for ax in 'xyz'}; sig_mean = []; nval = []
            for j in range(nd):
                A = {1: A_true[1]}
                for kk, k in enumerate(S.MOVING):
                    Ak = A_true[k].copy()
                    Ak[:, 2] += d / S.PIX_NM * np.array([math.cos(dirs[j, kk]), math.sin(dirs[j, kk])])
                    A[k] = Ak
                # 1. merge: FOV1 and FOV3 resampled onto the reference grid, then summed
                merged = stacks[1].copy()
                for k in S.MOVING:
                    q = S.apply_A(A[k], P_ref) - org[k]
                    merged += bilinear_gather(stacks[k], q[:, 0].reshape(CROP, CROP), q[:, 1].reshape(CROP, CROP))
                # 2. localize the merged spot (x, y, N, bg, sigma_x, sigma_y free)
                roi = merged[:, c0[1] - h:c0[1] + h + 1, c0[0] - h:c0[0] + h + 1]
                th, ok = fit_gauss_mle(torch.from_numpy(np.ascontiguousarray(roi)).to(dev))
                th = th.cpu().numpy(); ok = ok.cpu().numpy()
                xy = np.c_[th[:, 0] + c0[0] - h, th[:, 1] + c0[1] - h] + org[1]      # full-image ref coords
                sig = np.sqrt(th[:, 4] * th[:, 5])
                # 3. fixed x, y, sigma: amplitude in each FOV at the mapped position
                amps = np.full((a.n, 3), np.nan)
                for k in range(3):
                    pk = xy if k == S.REF else S.apply_A(A[k], xy)
                    amps[:, k] = photometry(stacks[k], frames, pk - org[k], sig)
                # 4. z by three-phase demodulation
                zm = fit_z(amps)
                good = ok & np.isfinite(zm)
                ex_ = (xy[good, 0] - p_ref[0, 0]) * S.PIX_NM
                ey_ = (xy[good, 1] - p_ref[0, 1]) * S.PIX_NM
                ez_ = wrap(zm[good] - (z % S.PERIOD_NM))
                for ax, v in (('x', ex_), ('y', ey_), ('z', ez_)):
                    bias[ax].append(float(np.mean(v))); sd[ax].append(float(np.std(v)))
                sig_mean.append(float(np.mean(sig[good])) * S.PIX_NM); nval.append(int(good.sum()))
            row = dict(z_nm=z, d_nm=d, n_valid=int(np.mean(nval)), merged_sigma_nm=float(np.mean(sig_mean)))
            for ax in 'xyz':
                row[f'precision_{ax}_nm'] = float(np.sqrt(np.mean(np.square(sd[ax]))))
                row[f'accuracy_{ax}_nm'] = float(np.sqrt(np.mean(np.square(bias[ax]))))
                row[f'bias_mean_{ax}_nm'] = float(np.mean(bias[ax]))
            rows.append(row)
        r0 = min((r for r in rows if r['z_nm'] == z), key=lambda r: r['d_nm'])
        with (out / 'reg_error_vs_z_merged.csv').open('w', newline='', encoding='utf-8') as fh:   # save after every z
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
        print(f'z = {z:5.0f} nm ({zi + 1}/{len(zs)}): d = {r0["d_nm"]:g} nm, precision x/y/z = {r0["precision_x_nm"]:.2f}/'
              f'{r0["precision_y_nm"]:.2f}/{r0["precision_z_nm"]:.2f} nm  [{time.time() - t0:.0f} s]', flush=True)
    with (out / 'reg_error_vs_z_merged.csv').open('w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    (out / 'settings.txt').write_text(str(vars(a)), encoding='utf-8')
    print(f'saved to {out}\nALL DONE', flush=True)


if __name__ == '__main__':
    main()
