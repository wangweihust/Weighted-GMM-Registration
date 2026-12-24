#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Fair benchmark of multi-channel registration for modulated SMLM (SiLM)
=====================================================================

Why a new metric
----------------
The old diagnostic ("median same-frame pair residual") re-pairs points with a
nearest-neighbour rule and measures the residual of those pairs.  That is the
objective function of the pairing method itself, so it favours pairing, it is
blind to wrong pairs (they are simply not found) and it mixes localisation noise
into the "registration error".

This script uses method-independent metrics instead:

Simulation (ground truth known)
  TRE  = target registration error = RMS over a 16 x 16 grid covering the whole
         128 x 128 ROI of |A_est(p) - A_true(p)|, in nm.  It does not depend on
         which points were detected or paired, and it includes errors in
         rotation / scale, not only translation.
  Fail = fraction of runs with TRE > 0.5 px (66.7 nm).
  Bound = weighted least squares on the *true* correspondences with the *true*
         per-point variances (an oracle that reaches the Cramer-Rao bound).
  All methods start from the same coarse initial value (FFT cross-correlation
  of the two localisation histograms) and fit the same 5-parameter model
  (tx, ty, log-scale, anisotropy, rotation, about the ROI centre).

Real data (no ground truth)
  Split-half reproducibility: estimate the transform from even frames and from
         odd frames of the same 200-frame group; precision of the full-group
         estimate = TRE(even, odd) / 2.
  Loop closure: estimate FOV1->FOV3 directly and compare it with the
         composition (FOV2->FOV3) o (FOV2->FOV1)^-1.  A biased method cannot
         close the loop.

Scenarios
  S1 channel-intensity imbalance (modulation depth m) + theory check G = <s2><1/s2>
  S2 molecule density at constant total molecules (overlapping PSFs merge)
  S3 detection asymmetry: misses + false positives in the moving channel
  S4 small samples (few frames, short windows)
  S5 end to end: lateral misregistration -> SiLM axial (z) error
  S6 photon-independent noise floor sigma0 (where GMM's advantage disappears)

Usage
  python registration_benchmark.py --out results_dir [--reps 60]
         [--realdata DIR_WITH_localizations_fovK.csv_and_group_parameters.csv]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares, minimize
from scipy.spatial import cKDTree

PIX_NM = 133.33          # camera pixel in sample plane (nm), as in the real run
ROI = 128
C = (ROI - 1) / 2.0      # transforms are parameterised about the ROI centre
FAIL_PX = 0.5
GRID = np.stack(np.meshgrid(np.linspace(0, ROI - 1, 16), np.linspace(0, ROI - 1, 16)), -1).reshape(-1, 2)

METHODS = {
    'xcorr': 'Cross-correlation (translation only)',
    'pair': 'Classic pairing (equal weights)',
    'pair_ransac': 'Pairing + RANSAC',
    'pair_w': 'Weighted pairing (1/s²)',
    'gmm_eq': 'Soft GMM, equal widths',
    'gmm': 'GMM, precision-weighted',
    'gmm_floor': 'GMM, floor-aware weights',
    'oracle': 'Bound (true pairs, true σ)',
}
COLORS = {'pair': '#E69F00', 'pair_ransac': '#CC79A7', 'pair_w': '#009E73', 'gmm_eq': '#999999',
          'gmm': '#0072B2', 'gmm_floor': '#56B4E9', 'oracle': '#000000', 'xcorr': '#8c564b'}


# --------------------------------------------------------------------------- transforms
def apply_q(q, x, y, jac=False):
    """Map reference coords -> moving coords. q = (tx, ty, log s, anisotropy, angle)."""
    tx, ty, ls, an, ang = q
    s, ca, sa = math.exp(ls), math.cos(ang), math.sin(ang)
    u, v = (x - C) * (1 + an), (y - C) * (1 - an)
    X, Y = s * (ca * u - sa * v), s * (sa * u + ca * v)
    xp, yp = X + C + tx, Y + C + ty
    if not jac:
        return xp, yp
    one, zero = np.ones_like(x), np.zeros_like(x)
    dx, dy = x - C, y - C
    Jx = np.stack([one, zero, X, s * (ca * dx + sa * dy), -Y], -1)
    Jy = np.stack([zero, one, Y, s * (sa * dx - ca * dy), X], -1)
    return xp, yp, Jx, Jy


def A_from_q(q):
    xp, yp = apply_q(q, np.array([0., 1., 0.]), np.array([0., 0., 1.]))
    return np.array([[xp[1] - xp[0], xp[2] - xp[0], xp[0]], [yp[1] - yp[0], yp[2] - yp[0], yp[0]]])


def tre_A(A1, A2, grid=GRID):
    d = grid @ (A1[:, :2] - A2[:, :2]).T + (A1[:, 2] - A2[:, 2])
    return float(np.sqrt((d ** 2).sum(1).mean()))


def tre_q(q1, q2):
    return tre_A(A_from_q(q1), A_from_q(q2))


def compose(A_outer, A_inner):
    M = np.vstack([A_inner, [0, 0, 1]])
    N = np.vstack([A_outer, [0, 0, 1]])
    return (N @ M)[:2]


def invert(A):
    return np.linalg.inv(np.vstack([A, [0, 0, 1]]))[:2]


# --------------------------------------------------------------------------- localisation precision
def mortensen_var(sp, N, b):
    """Per-axis localisation variance (px^2), Mortensen 2010, excess-noise factor 1."""
    s2 = sp ** 2 + 1 / 12.
    N = np.maximum(N, 1.0)
    return s2 / N * (16 / 9. + 8 * np.pi * s2 * np.maximum(b, 0) / N)


# --------------------------------------------------------------------------- simulation
PHI_REF, PHI_MOV = 2 * np.pi / 3, 0.0     # reference = FOV2, moving = FOV1


def _merge(x, y, w, r):
    """Union emitters closer than r (one fitted spot); photon-weighted centroid."""
    n = len(x)
    lab = np.arange(n)
    if n > 1 and r > 0:
        pairs = cKDTree(np.c_[x, y]).query_pairs(r, output_type='ndarray')
        if len(pairs):
            def find(i):
                while lab[i] != i:
                    lab[i] = lab[lab[i]]
                    i = lab[i]
                return i
            for a, b in pairs:
                ra, rb = find(a), find(b)
                if ra != rb:
                    lab[max(ra, rb)] = min(ra, rb)
            lab = np.array([find(i) for i in range(n)])
    _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    W = np.bincount(inv, w)
    X = np.bincount(inv, w * x) / np.maximum(W, 1e-12)
    Y = np.bincount(inv, w * y) / np.maximum(W, 1e-12)
    single = cnt[inv] == 1
    return X, Y, W, inv, single


def random_q(rng):
    return np.array([rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.normal(0, 0.002),
                     rng.normal(0, 0.0005), math.radians(rng.normal(0, 0.2))])


def simulate(rng, q_true, F=200, D=15, m=0.9, Nrange=(800, 1500), bg=(10, 50), psf=(1.0, 1.5),
             Ndet=50., merge_px=2.0, miss=0.0, fp=0.0, floor=0.0, P=240.):
    ref = {k: [] for k in ('frame', 'x', 'y', 'var', 'sp', 'N')}
    mov = {k: [] for k in ('frame', 'x', 'y', 'var', 'sp', 'N')}
    tr_i, tr_j, tr_v = [], [], []      # true singleton pairs for the oracle
    nr = nm = 0
    for f in range(F):
        n = rng.poisson(D)
        if n == 0:
            continue
        x, y = rng.uniform(1, ROI - 2, n), rng.uniform(1, ROI - 2, n)
        xm, ym = apply_q(q_true, x, y)
        ok = (xm > 1) & (xm < ROI - 2) & (ym > 1) & (ym < ROI - 2)
        x, y, xm, ym = x[ok], y[ok], xm[ok], ym[ok]
        n = len(x)
        if n == 0:
            continue
        z = rng.uniform(0, P, n)
        Nt = rng.uniform(*Nrange, n)
        sp = rng.uniform(*psf, n)
        Nr = Nt / 3 * (1 - m * np.cos(2 * np.pi * z / P + PHI_REF))
        Nm = Nt / 3 * (1 - m * np.cos(2 * np.pi * z / P + PHI_MOV))
        br, bm = rng.uniform(*bg), rng.uniform(*bg)
        out = []
        for (px, py, Nk, b, store) in ((x, y, Nr, br, ref), (xm, ym, Nm, bm, mov)):
            X, Y, W, inv, single = _merge(px, py, Nk, merge_px)
            SP = np.bincount(inv, sp * Nk) / np.maximum(W, 1e-12)
            det = W >= Ndet
            if store is mov and miss > 0:
                det &= rng.random(len(W)) >= miss
            var = mortensen_var(SP, W, b)
            sd = np.sqrt(var + floor ** 2)
            Xo = X + rng.normal(0, 1, len(X)) * sd
            Yo = Y + rng.normal(0, 1, len(Y)) * sd
            idx = np.full(len(W), -1)
            base = len(store['x']) and sum(len(a) for a in store['x'])
            keep = np.where(det)[0]
            idx[keep] = base + np.arange(len(keep))
            for k, v in (('frame', np.full(len(keep), f)), ('x', Xo[keep]), ('y', Yo[keep]),
                         ('var', var[keep]), ('sp', SP[keep]), ('N', W[keep])):
                store[k].append(v)
            out.append((inv, single, idx, var + floor ** 2))
        (ir, sr, idr, vr), (im_, sm, idm, vm) = out
        both = sr & sm & (idr[ir] >= 0) & (idm[im_] >= 0)
        tr_i.append(idr[ir][both]); tr_j.append(idm[im_][both]); tr_v.append(vr[ir][both] + vm[im_][both])
        if fp > 0:
            nfp = rng.poisson(fp * max(1, len(idm[idm >= 0])))
            if nfp:
                Nf = rng.uniform(Ndet, Nrange[1] / 3, nfp)
                spf = rng.uniform(*psf, nfp)
                vf = mortensen_var(spf, Nf, bm)
                for k, v in (('frame', np.full(nfp, f)), ('x', rng.uniform(1, ROI - 2, nfp)),
                             ('y', rng.uniform(1, ROI - 2, nfp)), ('var', vf), ('sp', spf), ('N', Nf)):
                    mov[k].append(v)
    cat = lambda d: {k: (np.concatenate(v) if len(v) else np.zeros(0)) for k, v in d.items()}
    ref, mov = cat(ref), cat(mov)
    truth = dict(i=np.concatenate(tr_i) if tr_i else np.zeros(0, int),
                 j=np.concatenate(tr_j) if tr_j else np.zeros(0, int),
                 s2=np.concatenate(tr_v) if tr_v else np.zeros(0))
    return ref, mov, truth


# --------------------------------------------------------------------------- methods
def xcorr_init(ref, mov, maxshift=6.0):
    """Translation from FFT cross-correlation of the two localisation histograms (0.5 px bins)."""
    bins = np.arange(0, ROI + 0.5, 0.5)
    if len(ref['x']) < 1 or len(mov['x']) < 1:
        return np.zeros(5)
    Hr, _, _ = np.histogram2d(ref['x'], ref['y'], bins=[bins, bins])
    Hm, _, _ = np.histogram2d(mov['x'], mov['y'], bins=[bins, bins])
    from scipy.ndimage import gaussian_filter
    Hr, Hm = gaussian_filter(Hr, 1.0), gaussian_filter(Hm, 1.0)
    Fc = np.fft.ifft2(np.fft.fft2(Hm) * np.conj(np.fft.fft2(Hr))).real
    Fc = np.fft.fftshift(Fc)
    c0 = np.array(Fc.shape) // 2
    lim = int(maxshift / 0.5)
    sub = Fc[c0[0] - lim:c0[0] + lim + 1, c0[1] - lim:c0[1] + lim + 1]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    def para(a, b, c):
        den = a - 2 * b + c
        return 0.0 if den == 0 else 0.5 * (a - c) / den
    di = para(sub[i - 1, j], sub[i, j], sub[i + 1, j]) if 0 < i < sub.shape[0] - 1 else 0.
    dj = para(sub[i, j - 1], sub[i, j], sub[i, j + 1]) if 0 < j < sub.shape[1] - 1 else 0.
    return np.array([(i - lim + di) * 0.5, (j - lim + dj) * 0.5, 0., 0., 0.])


def find_pairs(ref, mov, q, r):
    xp, yp = apply_q(q, ref['x'], ref['y'])
    OFF = 1e4
    if len(xp) == 0 or len(mov['x']) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    tm = cKDTree(np.c_[mov['x'], mov['y'], mov['frame'] * OFF])
    tr = cKDTree(np.c_[xp, yp, ref['frame'] * OFF])
    d1, j = tm.query(np.c_[xp, yp, ref['frame'] * OFF], distance_upper_bound=r)
    d2, i = tr.query(np.c_[mov['x'], mov['y'], mov['frame'] * OFF], distance_upper_bound=r)
    ok = np.isfinite(d1)
    ii = np.where(ok)[0]
    jj = j[ok]
    mutual = i[jj] == ii
    return ii[mutual], jj[mutual]


def fit_ls(xr, yr, xm, ym, q0, w=None):
    sw = np.ones_like(xr) if w is None else np.sqrt(w / np.mean(w))
    def res(q):
        xp, yp = apply_q(q, xr, yr)
        return np.r_[sw * (xp - xm), sw * (yp - ym)]
    def jac(q):
        _, _, Jx, Jy = apply_q(q, xr, yr, jac=True)
        return np.vstack([sw[:, None] * Jx, sw[:, None] * Jy])
    return least_squares(res, q0, jac=jac, method='lm', x_scale=[1, 1, 1e-3, 1e-3, 1e-3]).x


def m_pairing(ref, mov, q0, weighted=False, radii=(1.0, 0.7, 0.7), floor=0.0):
    q = q0.copy()
    for r in radii:
        i, j = find_pairs(ref, mov, q, r)
        if len(i) < 3:
            return q, len(i)
        w = 1.0 / (ref['var'][i] + mov['var'][j] + 2 * floor ** 2) if weighted else None
        q = fit_ls(ref['x'][i], ref['y'][i], mov['x'][j], mov['y'][j], q, w)
    return q, len(i)


def _sim2(p, m):
    """2-point similarity (complex form) about ROI centre."""
    pc, mc = p - (C + 1j * C), m - (C + 1j * C)
    a = (mc[1] - mc[0]) / (pc[1] - pc[0])
    return a, mc[0] - a * pc[0]


def m_ransac(ref, mov, q0, rng, thr=0.5, iters=200):
    i, j = find_pairs(ref, mov, q0, 1.0)
    if len(i) < 3:
        return q0.copy(), len(i)
    p = ref['x'][i] + 1j * ref['y'][i]
    mm = mov['x'][j] + 1j * mov['y'][j]
    pc, mc = p - (C + 1j * C), mm - (C + 1j * C)
    best = None
    for _ in range(iters):
        s = rng.choice(len(i), 2, replace=False)
        if abs(pc[s[1]] - pc[s[0]]) < 3:
            continue
        a, b = _sim2(p[s], mm[s])
        inl = np.abs(a * pc + b - mc) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        best = np.ones(len(i), bool)
    q = fit_ls(ref['x'][i][best], ref['y'][i][best], mov['x'][j][best], mov['y'][j][best], q0)
    i, j = find_pairs(ref, mov, q, 0.7)
    if len(i) >= 3:
        q = fit_ls(ref['x'][i], ref['y'][i], mov['x'][j], mov['y'][j], q)
    return q, len(i)


def m_gmm(ref, mov, q0, weighted=True, floor=0.0, c_eff=3.0, kappas=(2.0, 1.0, 0.5, 0.25, 0.0),
          win=(2.0, 0.5, 0.02, 0.01), min_pairs=3):
    """Fine-kernel same-frame GMM (numpy port of gmm_gpu.gmm_fine_group).
    E = sum_ij exp(-|A(r_i) - m_j|^2 / (2 s_ij^2)),
    s_ij^2 = c^2 (sigma_i^2 + sigma_j^2 [+ 2 floor^2]) + (kappa sigma_psf)^2   (weighted)
    s_ij^2 = c^2 * 2 * median(sigma^2)                + (kappa sigma_psf)^2   (equal widths)
    """
    if len(ref['x']) < 3 or len(mov['x']) < 3:
        return q0.copy(), 0
    vr = ref['var'] + floor ** 2
    vm = mov['var'] + floor ** 2
    vmed = np.median(np.r_[vr, vm])
    spsf = float(np.median(np.r_[ref['sp'], mov['sp']]))
    OFF = 1e4
    lo = q0 - np.array([win[0], win[0], math.log1p(win[2]), win[3], math.radians(win[1])])
    hi = q0 + np.array([win[0], win[0], math.log1p(win[2]), win[3], math.radians(win[1])])
    tm = cKDTree(np.c_[mov['x'], mov['y'], mov['frame'] * OFF])
    q = q0.copy()
    npair = 0
    for kap in kappas:
        xp, yp = apply_q(q, ref['x'], ref['y'])
        vmax = max(vr.max(), vm.max()) if weighted else vmed
        smax = math.sqrt(c_eff ** 2 * 2 * vmax + (kap * spsf) ** 2)
        rad = min(4 * smax + 0.5, 6.0)
        sm = cKDTree(np.c_[xp, yp, ref['frame'] * OFF]).sparse_distance_matrix(tm, rad, output_type='coo_matrix')
        ii, jj = sm.row, sm.col
        if len(ii) < min_pairs:
            break
        npair = len(ii)
        S2 = (c_eff ** 2 * (vr[ii] + vm[jj]) if weighted else c_eff ** 2 * 2 * vmed) + (kap * spsf) ** 2
        xr, yr, xm, ym = ref['x'][ii], ref['y'][ii], mov['x'][jj], mov['y'][jj]

        def fun(qq):
            px, py, Jx, Jy = apply_q(qq, xr, yr, jac=True)
            dx, dy = px - xm, py - ym
            e = np.exp(-(dx * dx + dy * dy) / (2 * S2))
            g = ((e * dx / S2)[:, None] * Jx + (e * dy / S2)[:, None] * Jy).sum(0)
            return -e.sum(), g
        q = minimize(fun, q, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)),
                     options={'maxiter': 300, 'ftol': 1e-12}).x
    return q, npair


def m_oracle(ref, mov, truth, q_true):
    i, j = truth['i'], truth['j']
    if len(i) < 3:
        return q_true.copy()
    return fit_ls(ref['x'][i], ref['y'][i], mov['x'][j], mov['y'][j], q_true, 1.0 / truth['s2'])


def run_methods(ref, mov, q0, rng, methods, floor_known=0.0):
    out = {}
    for m in methods:
        t = time.perf_counter()
        if m == 'xcorr':
            q, n = q0.copy(), 0
        elif m == 'pair':
            q, n = m_pairing(ref, mov, q0)
        elif m == 'pair_w':
            q, n = m_pairing(ref, mov, q0, weighted=True)
        elif m == 'pair_ransac':
            q, n = m_ransac(ref, mov, q0, rng)
        elif m == 'gmm_eq':
            q, n = m_gmm(ref, mov, q0, weighted=False)
        elif m == 'gmm':
            q, n = m_gmm(ref, mov, q0, weighted=True)
        elif m == 'gmm_floor':
            q, n = m_gmm(ref, mov, q0, weighted=True, floor=floor_known)
        else:
            raise ValueError(m)
        out[m] = (q, n, time.perf_counter() - t)
    return out


# --------------------------------------------------------------------------- scenarios
BASE = dict(F=200, D=15, m=0.9, miss=0.0, fp=0.0, floor=0.0, merge_px=2.0)
SIM_METHODS = ['xcorr', 'pair', 'pair_ransac', 'pair_w', 'gmm_eq', 'gmm']


def scenarios():
    S = []
    for m in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98):
        S.append(('S1', 'modulation depth m', m, dict(BASE, m=m)))
    for D in (5, 15, 40, 80, 150, 250):          # constant ~3000 molecules per estimate
        S.append(('S2', 'molecules per frame', D, dict(BASE, D=D, F=int(round(3000 / D)))))
    for fp in (0.0, 0.1, 0.25, 0.5, 1.0):
        S.append(('S3', 'false-positive fraction (miss 30%)', fp, dict(BASE, miss=0.3, fp=fp)))
    for F in (1, 2, 5, 10, 20, 50):
        S.append(('S4', 'frames per estimate (10 mol/frame)', F, dict(BASE, F=F, D=10)))
    for s0 in (0.0, 0.03, 0.06, 0.1, 0.15):
        S.append(('S6', 'noise floor sigma0 (px)', s0, dict(BASE, floor=s0)))
    return S


def run_simulations(reps=60, seed=20261209, log=print):
    rows, params = [], []
    S = scenarios()
    t0 = time.time()
    for si, (scen, xname, xval, kw) in enumerate(S):
        methods = SIM_METHODS + (['gmm_floor'] if scen == 'S6' else [])
        for r in range(reps):
            rng = np.random.default_rng([seed, si, r])
            q_true = random_q(rng)
            ref, mov, truth = simulate(rng, q_true, **kw)
            q0 = xcorr_init(ref, mov)
            res = run_methods(ref, mov, q0, rng, methods, floor_known=kw['floor'])
            res['oracle'] = (m_oracle(ref, mov, truth, q_true), len(truth['i']), 0.0)
            s2 = truth['s2']
            G = float(np.mean(s2) * np.mean(1 / s2)) if len(s2) > 2 else np.nan
            for m, (q, n, dt) in res.items():
                tre = tre_q(q, q_true)
                rows.append(dict(scenario=scen, xname=xname, x=xval, rep=r, method=m, tre_px=tre,
                                 tre_nm=tre * PIX_NM, fail=tre > FAIL_PX, n_used=n, seconds=dt,
                                 n_ref=len(ref['x']), n_mov=len(mov['x']), n_true_pairs=len(truth['i']), G=G))
                params.append(dict(scenario=scen, x=xval, rep=r, method=m, **{f'q{k}': q[k] for k in range(5)},
                                   **{f'qt{k}': q_true[k] for k in range(5)}))
        log(f'{scen} x={xval}: done ({time.time() - t0:.0f} s)')
    return pd.DataFrame(rows), pd.DataFrame(params)


def summarise(df):
    g = df.groupby(['scenario', 'xname', 'x', 'method'])
    s = g.agg(n=('tre_nm', 'size'), median_tre_nm=('tre_nm', 'median'),
              q25=('tre_nm', lambda v: v.quantile(.25)), q75=('tre_nm', lambda v: v.quantile(.75)),
              p90=('tre_nm', lambda v: v.quantile(.9)), fail_rate=('fail', 'mean'),
              median_seconds=('seconds', 'median'), median_G=('G', 'median'),
              median_true_pairs=('n_true_pairs', 'median')).reset_index()
    return s


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_tests(df, a='gmm', bs=('pair', 'pair_w', 'pair_ransac', 'gmm_eq'), nboot=2000, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for (scen, x), d in df.groupby(['scenario', 'x']):
        W = d.pivot(index='rep', columns='method', values='tre_nm')
        for b in bs:
            if a not in W or b not in W:
                continue
            u = W[[a, b]].dropna()
            diff = u[b] - u[a]
            try:
                p = stats.wilcoxon(u[b], u[a]).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p = 1.0
            ratio = (u[b].median() / u[a].median()) if u[a].median() > 0 else np.nan
            boots = [np.median(rng.choice(diff.values, len(diff))) for _ in range(nboot)]
            out.append(dict(scenario=scen, x=x, comparison=f'{b} vs {a}', n=len(u),
                            median_diff_nm=float(diff.median()), ci95_lo=float(np.percentile(boots, 2.5)),
                            ci95_hi=float(np.percentile(boots, 97.5)), ratio_of_medians=float(ratio),
                            frac_a_better=float((u[a] < u[b]).mean()), p_wilcoxon=float(p)))
    T = pd.DataFrame(out)
    T['p_holm'] = np.nan
    for c, d in T.groupby('comparison'):
        T.loc[d.index, 'p_holm'] = holm(d.p_wilcoxon.values)
    return T


# --------------------------------------------------------------------------- S5: lateral error -> z error
PHIS = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])   # FOV1, FOV2 (reference), FOV3


def z_from_I(I):
    th = np.arctan2((I * np.sin(PHIS)).sum(-1), -(I * np.cos(PHIS)).sum(-1))
    return th


def z_bias(d1, d3, z, sig_psf=1.2, m=0.9, P=240.):
    """Bias of 3-phase SiLM z when FOV1/FOV3 photometry is taken at a position offset by d1/d3 (px).
    A Gaussian amplitude fit at a position offset d returns N * exp(-d^2 / (4 sigma^2))."""
    th = 2 * np.pi * z / P
    I = (1 - m * np.cos(th[:, None] + PHIS[None]))
    f = np.ones_like(I)
    f[:, 0] = np.exp(-d1 ** 2 / (4 * sig_psf ** 2))
    f[:, 2] = np.exp(-d3 ** 2 / (4 * sig_psf ** 2))
    dth = np.angle(np.exp(1j * (z_from_I(I * f) - z_from_I(I))))
    return dth * P / (2 * np.pi)


def run_s5(params, rng_seed=5, nmol=4000, real_drift=None):
    rng = np.random.default_rng(rng_seed)
    curve = []
    z = rng.uniform(0, 240, nmol)
    for d in np.linspace(0, 0.6, 25):
        b = z_bias(np.full(nmol, d), np.full(nmol, d), z)
        curve.append(dict(offset_px=d, offset_nm=d * PIX_NM, z_rms_nm=float(np.sqrt(np.mean(b ** 2)))))
    curve = pd.DataFrame(curve)
    P = params[(params.scenario == 'S1') & (params.x == 0.9)]
    per = []
    for m, d in P.groupby('method'):
        d = d.sort_values('rep')
        Q = d[[f'q{k}' for k in range(5)]].values
        QT = d[[f'qt{k}' for k in range(5)]].values
        for r in range(0, len(d) - 1, 2):                  # two runs = FOV1 and FOV3
            p = rng.uniform(0, ROI - 1, (nmol, 2))
            d1 = np.linalg.norm(np.stack(apply_q(Q[r], p[:, 0], p[:, 1]), 1) - np.stack(apply_q(QT[r], p[:, 0], p[:, 1]), 1), axis=1)
            d3 = np.linalg.norm(np.stack(apply_q(Q[r + 1], p[:, 0], p[:, 1]), 1) - np.stack(apply_q(QT[r + 1], p[:, 0], p[:, 1]), 1), axis=1)
            b = z_bias(d1, d3, rng.uniform(0, 240, nmol))
            per.append(dict(method=m, pair=r // 2, z_rms_nm=float(np.sqrt(np.mean(b ** 2))),
                            z_p95_nm=float(np.percentile(np.abs(b), 95))))
    if real_drift is not None:
        for g, (d1, d3) in enumerate(real_drift):
            b = z_bias(np.full(nmol, d1), np.full(nmol, d3), rng.uniform(0, 240, nmol))
            per.append(dict(method='fixed_calibration_real_drift', pair=g,
                            z_rms_nm=float(np.sqrt(np.mean(b ** 2))), z_p95_nm=float(np.percentile(np.abs(b), 95))))
    return curve, pd.DataFrame(per)


# --------------------------------------------------------------------------- real data
REAL_METHODS = ['pair', 'pair_ransac', 'pair_w', 'gmm_eq', 'gmm', 'gmm_floor']


def load_real(folder, adu_per_photon=1.0):
    folder = Path(folder)
    L = {}
    for k in (1, 2, 3):
        d = pd.read_csv(folder / f'localizations_fov{k}.csv')
        N = d.N.values / adu_per_photon
        bg = d.bg.values / adu_per_photon
        sp = np.sqrt(d.sx.values * d.sy.values)
        L[k] = dict(frame=d.frame.values.astype(np.int64), x=d.x.values, y=d.y.values,
                    var=mortensen_var(sp, N, bg), sp=sp, N=N)
    G = pd.read_csv(folder / 'group_parameters.csv')
    return L, G


def subset(c, mask):
    return {k: v[mask] for k, v in c.items()}


def estimate_floor(L, groups):
    """Photon-independent floor sigma0 (px) from bright same-frame pairs of the stored pairing result."""
    est = []
    for k in (1, 3):
        res, s2 = [], []
        for _, r in groups[groups.fov == k].iterrows():
            A = np.array([[r.local_A00, r.local_A01, r.local_A02], [r.local_A10, r.local_A11, r.local_A12]])
            mr = (L[2]['frame'] >= r.start_frame) & (L[2]['frame'] < r.end_frame_exclusive)
            mm = (L[k]['frame'] >= r.start_frame) & (L[k]['frame'] < r.end_frame_exclusive)
            R, M = subset(L[2], mr), subset(L[k], mm)
            P = np.c_[R['x'], R['y']] @ A[:, :2].T + A[:, 2]
            t = cKDTree(np.c_[M['x'], M['y'], M['frame'] * 1e4])
            dd, j = t.query(np.c_[P, R['frame'] * 1e4], distance_upper_bound=0.7)
            ok = np.isfinite(dd)
            res.append(np.c_[M['x'][j[ok]], M['y'][j[ok]]] - P[ok])
            s2.append(np.c_[R['var'][ok] + M['var'][j[ok]], np.minimum(R['N'][ok], M['N'][j[ok]])])
        res, s2 = np.vstack(res), np.vstack(s2)
        bright = s2[:, 1] >= np.quantile(s2[:, 1], 0.8)
        emp = np.mean(res[bright] ** 2)                       # per-axis variance
        est.append(max(0.0, (emp - np.median(s2[bright, 0])) / 2))
    return float(np.sqrt(np.mean(est)))


def run_realdata(folder, step=4, seed=7, adu_per_photon=1.0, log=print):
    L, G = load_real(folder, adu_per_photon)
    gp = G[G.method == 'pairs']
    floor = estimate_floor(L, gp)
    log(f'real data: estimated photon-independent floor sigma0 = {floor:.3f} px')
    groups = gp[gp.fov == 1].sort_values('group')
    groups = groups.iloc[::step]
    rng = np.random.default_rng(seed)
    rows, loop = [], []
    for _, r in groups.iterrows():
        sel = {k: subset(L[k], (L[k]['frame'] >= r.start_frame) & (L[k]['frame'] < r.end_frame_exclusive)) for k in (1, 2, 3)}
        full = {}
        for k in (1, 3):
            q0 = xcorr_init(sel[2], sel[k])
            res = run_methods(sel[2], sel[k], q0, rng, REAL_METHODS, floor_known=floor)
            half = {}
            for parity in (0, 1):
                a = subset(sel[2], sel[2]['frame'] % 2 == parity)
                b = subset(sel[k], sel[k]['frame'] % 2 == parity)
                half[parity] = run_methods(a, b, q0, rng, REAL_METHODS, floor_known=floor)
            for m in REAL_METHODS:
                full[(m, k)] = A_from_q(res[m][0])
                rep = tre_q(half[0][m][0], half[1][m][0]) / 2
                rows.append(dict(group=int(r.group), fov=k, method=m, splithalf_precision_px=rep,
                                 splithalf_precision_nm=rep * PIX_NM, n_used=res[m][1], seconds=res[m][2]))
        q0 = xcorr_init(sel[1], sel[3])
        res13 = run_methods(sel[1], sel[3], q0, rng, REAL_METHODS, floor_known=floor)
        for m in REAL_METHODS:
            A13_comp = compose(full[(m, 3)], invert(full[(m, 1)]))
            e = tre_A(A_from_q(res13[m][0]), A13_comp)
            loop.append(dict(group=int(r.group), method=m, loop_closure_px=e, loop_closure_nm=e * PIX_NM))
        log(f'real group {int(r.group)} done')
    # drift relative to the first-200-frame calibration, for S5 ("no dynamic correction")
    drift = []
    for k in (1, 3):
        d = gp[gp.fov == k].sort_values('group')
        drift.append(np.hypot(d.local_A02.values - d.local_A02.values[0], d.local_A12.values - d.local_A12.values[0]))
    return pd.DataFrame(rows), pd.DataFrame(loop), floor, list(zip(drift[0], drift[1]))


def real_tests(rep, loop, a=('gmm_floor', 'gmm'), b='pair'):
    """Paired Wilcoxon tests across groups (real data), Holm-corrected."""
    out = []
    for name, D, col, keys in (('split-half precision', rep, 'splithalf_precision_nm', ['group', 'fov']),
                               ('loop closure', loop, 'loop_closure_nm', ['group'])):
        W = D.pivot_table(index=keys, columns='method', values=col)
        for m in W.columns:
            if m == b:
                continue
            u = W[[m, b]].dropna()
            p = stats.wilcoxon(u[m], u[b]).pvalue
            out.append(dict(metric=name, comparison=f'{m} vs {b}', n=len(u), median_method_nm=u[m].median(),
                            median_pair_nm=u[b].median(), ratio_pair_over_method=u[b].median() / u[m].median(),
                            frac_method_better=float((u[m] < u[b]).mean()), p_wilcoxon=p))
    T = pd.DataFrame(out)
    T['p_holm'] = holm(T.p_wilcoxon.values)
    return T


# --------------------------------------------------------------------------- figures (plain matplotlib)
def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400,
                         'savefig.bbox': 'tight', 'axes.titlelocation': 'left'})


def _line(ax, S, scen, methods, ycol='median_tre_nm', band=True, ls_map=None):
    for m in methods:
        d = S[(S.scenario == scen) & (S.method == m)].sort_values('x')
        if d.empty:
            continue
        lw = 2.0 if m == 'gmm' else 1.2
        ls = '--' if m == 'oracle' else '-'
        ax.plot(d.x, d[ycol], ls, color=COLORS[m], lw=lw, marker='o' if m != 'oracle' else None, ms=3,
                label=METHODS[m], zorder=3 if m == 'gmm' else 2)
        if band and ycol == 'median_tre_nm' and m in ('gmm', 'pair'):
            ax.fill_between(d.x, d.q25, d.q75, color=COLORS[m], alpha=0.15, lw=0)


def fig_s1(S, df):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ms = ['pair', 'pair_ransac', 'pair_w', 'gmm_eq', 'gmm', 'oracle']
    _line(axs[0], S, 'S1', ms)
    axs[0].set_xlabel('Modulation depth m (channel imbalance)')
    axs[0].set_ylabel('Registration error, TRE (nm)')
    axs[0].set_title('Weighting helps as channels become unequal')
    axs[0].set_ylim(bottom=0)
    d = df[df.scenario == 'S1'].pivot_table(index=['x', 'rep'], columns='method', values='tre_nm')
    Gs = df[(df.scenario == 'S1') & (df.method == 'gmm')].set_index(['x', 'rep']).G
    ratio = (d['pair'] / d['gmm']).rename('r').to_frame().join(Gs)
    gb = ratio.groupby(level=0).agg(G=('G', 'median'), r=('r', 'median'), lo=('r', lambda v: v.quantile(.25)),
                                    hi=('r', lambda v: v.quantile(.75)))
    ratio_w = (d['pair'] / d['pair_w']).groupby(level=0).median()
    axs[1].scatter(ratio.G, ratio.r, s=4, color=COLORS['gmm'], alpha=0.25, lw=0)
    axs[1].errorbar(gb.G, gb.r, yerr=[gb.r - gb.lo, gb.hi - gb.r], fmt='o', color=COLORS['gmm'], ms=4,
                    capsize=2, label='Pairing / GMM (median, IQR)')
    axs[1].plot(gb.G, ratio_w.values, 's', color=COLORS['pair_w'], ms=4, label='Pairing / weighted pairing')
    gg = np.linspace(1, max(gb.G.max(), 1.5) * 1.05, 50)
    axs[1].plot(gg, np.sqrt(gg), 'k--', lw=1, label='Theory √G')
    axs[1].axhline(1, color='0.6', lw=0.8)
    axs[1].set_xlabel('Precision heterogeneity G = ⟨s²⟩⟨1/s²⟩')
    axs[1].set_ylabel('Error ratio (pairing / method)')
    axs[1].set_title('Gain follows √G')
    axs[1].set_ylim(0.5, 3.2)          # a few single runs above 3.2 are clipped
    axs[1].legend(loc='upper left', fontsize=7, ncol=1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return fig


def fig_s234(S, df=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    ms = ['pair', 'pair_ransac', 'pair_w', 'gmm_eq', 'gmm', 'oracle']
    for c, (scen, xl, title, logx, logy) in enumerate([
            ('S2', 'Molecules per frame', 'High density', True, False),
            ('S3', 'False / true spots (30% missed)', 'Misses + false spots', False, False),
            ('S4', 'Frames per estimate', 'Short windows', True, True)]):
        ax = axs[c]
        _line(ax, S, scen, ms)
        ax.set_title(title)
        ax.set_xlabel(xl)
        if logx:
            ax.set_xscale('log')
            from matplotlib.ticker import FormatStrFormatter
            ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        if logy:
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_yticks([3, 10, 30])
        else:
            ax.set_ylim(bottom=0)
    axs[0].set_ylabel('Median TRE (nm)')
    if df is not None:
        f1 = df[(df.scenario == 'S4') & (df.x == 1) & (df.method.isin(['pair', 'gmm']))].groupby('method').fail.mean()
        axs[2].text(0.97, 0.97, 'Single frame: TRE > 0.5 px in\n%d%% (pairing), %d%% (GMM) of runs' % (100 * f1['pair'], 100 * f1['gmm']),
                    transform=axs[2].transAxes, ha='right', va='top', fontsize=7)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    return fig


def fig_s56(S, curve, zper, summ_real_drift=True):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    axs[0].plot(curve.offset_nm, curve.z_rms_nm, 'k-', lw=1.5)
    axs[0].set_xlabel('Lateral misregistration (nm)')
    axs[0].set_ylabel('Axial (z) bias, RMS (nm)')
    axs[0].set_title('Lateral error becomes z error')
    order = ['pair', 'pair_ransac', 'pair_w', 'gmm_eq', 'gmm', 'oracle']
    labels, data, cols = [], [], []
    for m in (order + ['fixed_calibration_real_drift']) if len(zper) else []:   # empty when --reps < 2
        v = zper[zper.method == m].z_rms_nm.values
        if len(v):
            data.append(v)
            labels.append({'fixed_calibration_real_drift': 'Fixed calib.', 'pair': 'Pairing', 'pair_ransac': 'RANSAC',
                           'pair_w': 'W. pairing', 'gmm_eq': 'Soft GMM', 'gmm': 'GMM', 'oracle': 'Bound'}[m])
            cols.append(COLORS.get(m, '#D55E00'))
    bp = axs[1].boxplot(data if data else [[np.nan]], orientation='vertical', patch_artist=True, widths=0.6, showfliers=False)
    for p, c in zip(bp['boxes'], cols):
        p.set_facecolor(c); p.set_alpha(0.6)
    for med in bp['medians']:
        med.set_color('k')
    axs[1].set_xticks(range(1, len(labels) + 1), labels, rotation=60, ha='right', fontsize=7)
    axs[1].set_yscale('log')
    axs[1].set_ylabel('z bias, RMS (nm)')
    axs[1].set_title('z bias per method')
    _line(axs[2], S, 'S6', ['pair', 'pair_w', 'gmm', 'gmm_floor', 'oracle'])
    axs[2].set_xlabel('Noise floor σ₀ (px)')
    axs[2].set_ylabel('Median TRE (nm)')
    axs[2].set_title('A floor erases the gain')
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return fig


def fig_real(rep, loop, floor):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, D, col, yl, t in ((axs[0], rep, 'splithalf_precision_nm', 'Split-half precision (nm)', 'Reproducibility (even vs odd frames)'),
                              (axs[1], loop, 'loop_closure_nm', 'Loop-closure error (nm)', 'Consistency FOV1→2→3')):
        for i, m in enumerate(REAL_METHODS):
            v = D[D.method == m][col].values
            x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=5, color=COLORS[m], alpha=0.5, lw=0)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color='k', lw=1.5)
        ax.set_xticks(range(len(REAL_METHODS)), [METHODS[m].replace(', ', '\n').replace(' (', '\n(') for m in REAL_METHODS],
                      rotation=60, ha='right', fontsize=7)
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='registration_benchmark_results')
    ap.add_argument('--reps', type=int, default=60)
    ap.add_argument('--realdata', default=None)
    ap.add_argument('--real-step', type=int, default=4, help='use every k-th 200-frame group')
    ap.add_argument('--adu-per-photon', type=float, default=1.0)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, params = run_simulations(a.reps)
    df.to_csv(out / 'sim_trials.csv', index=False)
    params.to_csv(out / 'sim_parameters.csv', index=False)
    S = summarise(df); S.to_csv(out / 'sim_summary.csv', index=False)
    T = paired_tests(df); T.to_csv(out / 'sim_paired_tests.csv', index=False)
    real_drift = None
    if a.realdata:
        rep, loop, floor, real_drift = run_realdata(a.realdata, step=a.real_step, adu_per_photon=a.adu_per_photon)
        rep.to_csv(out / 'real_splithalf.csv', index=False)
        loop.to_csv(out / 'real_loopclosure.csv', index=False)
        real_tests(rep, loop).to_csv(out / 'real_paired_tests.csv', index=False)
        json.dump({'floor_sigma0_px': floor}, open(out / 'real_floor.json', 'w'))
    curve, zper = run_s5(params, real_drift=real_drift)
    curve.to_csv(out / 's5_zbias_curve.csv', index=False); zper.to_csv(out / 's5_zbias_per_method.csv', index=False)
    _style()
    import matplotlib.pyplot as plt
    for name, fig in (('fig1_S1_imbalance_theory.png', fig_s1(S, df)), ('fig2_S2_S3_S4.png', fig_s234(S, df)),
                      ('fig3_S5_S6.png', fig_s56(S, curve, zper))):
        fig.savefig(out / name); plt.close(fig)
    if a.realdata:
        fig = fig_real(rep, loop, floor); fig.savefig(out / 'fig4_realdata.png'); plt.close(fig)
    print('done ->', out)


if __name__ == '__main__':
    main()
