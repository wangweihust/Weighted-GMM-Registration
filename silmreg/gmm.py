# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Localization-precision-weighted Gaussian mixture model (GMM) registration (manuscript Eq. 1-2).

Reference points r_i (FOV2) form the mixture; moving points m_j are compared with the
mapped reference points A(r_i) of the SAME frame only:

    E(A) = sum_(i,j same frame) exp( -|A(r_i) - m_j|^2 / (2 s_ij^2) ),
    s_ij^2 = c^2 (sigma_i^2 + sigma_j^2 + 2 sigma0^2) + (kappa w)^2,

sigma_i, sigma_j : Mortensen localization precision of each point (px),
sigma0           : optional photon-independent precision floor (px; 0 in the simulations),
c                : kernel factor (3),
w                : median PSF sigma (px); kappa is annealed 2, 1, 0.5, 0.25, 0.

Transform: similarity about the FOV centre (tx, ty, log s, angle; anisotropy fixed at 0 by
the search window), maximised with L-BFGS-B inside a window around the initial value
(+-2 px, +-0.5 deg, +-2 %). Only pairs within 4 s_max are evaluated (k-d tree, rebuilt at
every kappa level). Gradients by PyTorch autograd (GPU if available).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize

DEFAULT_KAPPAS = (2.0, 1.0, 0.5, 0.25, 0.0)
DEFAULT_WINDOW = (2.0, 0.5, 0.02, 0.0)          # translation px, rotation deg, relative scale, anisotropy


def localization_precision(sx, sy, N, bg, emccd=False):
    """Mortensen et al. (2010), pixel size a = 1:
    sigma^2 = F * (s_a^2 / N) * (16/9 + 8 pi s_a^2 b / N),  s_a^2 = s^2 + 1/12, F = 2 for EMCCD, 1 otherwise."""
    s2 = np.asarray(sx, np.float64) * np.asarray(sy, np.float64) + 1.0 / 12.0
    N = np.clip(np.asarray(N, np.float64), 1.0, None)
    b = np.clip(np.asarray(bg, np.float64), 0.0, None)
    v = (2.0 if emccd else 1.0) * s2 / N * (16.0 / 9.0 + 8.0 * np.pi * s2 * b / N)
    return np.sqrt(np.clip(v, 1e-6, None))


def A_from_center_params(q, cs):
    """q = (tx, ty, log_s, aniso, angle): A(p) = s R(angle) diag(1+an, 1-an) (p - c) + c + t."""
    tx, ty, ls, an, ang = q
    c = (cs - 1) / 2.0
    M = math.exp(ls) * np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]) @ np.diag([1 + an, 1 - an])
    return np.c_[M, np.array([c + tx, c + ty]) - M @ np.array([c, c])]


def center_params_from_A(A, cs):
    c = (cs - 1) / 2.0
    M = np.asarray(A, np.float64)[:, :2]
    ang = math.atan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])
    s = math.sqrt(abs(np.linalg.det(M)))
    t = M @ np.array([c, c]) + np.asarray(A)[:, 2] - c
    return np.array([t[0], t[1], math.log(s), 0.0, ang])


def gmm_register(ref, mov, g0, g1, A0, cs, kappas=DEFAULT_KAPPAS, same_frame=True, win=DEFAULT_WINDOW,
                 device='cpu', min_pairs=10, c_eff=3.0, sigma0=0.0, emccd=False):
    """ref / mov: point clouds dict(frame, x, y, sx, sy, N, bg); A0: initial value (ref -> mov, 2 x 3).
    Returns (A 2 x 3, number of point pairs at the last kappa level)."""
    from scipy.spatial import cKDTree
    dev = torch.device(device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu')
    mr = (ref['frame'] >= g0) & (ref['frame'] < g1); mm = (mov['frame'] >= g0) & (mov['frame'] < g1)
    if mr.sum() < 3 or mm.sum() < 3:
        return np.asarray(A0, np.float64), 0

    def prec(c, m):
        if 'N' in c and len(c['N']):
            p = localization_precision(c['sx'][m], c['sy'][m], c['N'][m], c['bg'][m], emccd=emccd)
        else:
            p = np.full(m.sum(), 0.1 * 1.3)
        return np.sqrt(p ** 2 + sigma0 ** 2) if sigma0 > 0 else p
    xr, yr, fr, sr = ref['x'][mr], ref['y'][mr], ref['frame'][mr].astype(np.float64), prec(ref, mr)
    xm, ym, fm, sm = mov['x'][mm], mov['y'][mm], mov['frame'][mm].astype(np.float64), prec(mov, mm)
    spsf = float(np.median(np.r_[ref['sx'][mr], mov['sx'][mm]]))
    OFF = 1.0e4 if same_frame else 0.0
    q0 = center_params_from_A(A0, cs)
    lo = q0 - np.array([win[0], win[0], math.log1p(win[2]), win[3], math.radians(win[1])])
    hi = q0 + np.array([win[0], win[0], math.log1p(win[2]), win[3], math.radians(win[1])])
    bounds = list(zip(lo, hi))
    c = (cs - 1) / 2.0
    tree_m = cKDTree(np.c_[xm + fm * OFF, ym])
    t64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
    q = q0.copy(); npair = 0
    for kap in kappas:
        A = A_from_center_params(q, cs)
        X = A[0, 0] * xr + A[0, 1] * yr + A[0, 2]; Y = A[1, 0] * xr + A[1, 1] * yr + A[1, 2]
        smax = math.sqrt(c_eff ** 2 * 2 * max(sr.max(), sm.max()) ** 2 + (kap * spsf) ** 2)
        rad = 4.0 * smax + 0.5
        lists = cKDTree(np.c_[X + fr * OFF, Y]).query_ball_tree(tree_m, rad)
        ii = np.repeat(np.arange(len(lists)), [len(l) for l in lists])
        jj = np.fromiter((j for l in lists for j in l), dtype=np.int64, count=len(ii))
        if len(ii) < min_pairs:
            break
        npair = len(ii)
        XR, YR = t64(xr[ii]), t64(yr[ii]); XM, YM = t64(xm[jj]), t64(ym[jj])
        S2 = t64(c_eff ** 2 * (sr[ii] ** 2 + sm[jj] ** 2) + (kap * spsf) ** 2)
        # No 1/(2 pi s^2) prefactor: each pair then acts in the gradient with weight ~1/s^2,
        # i.e. inverse localization variance; distant (mismatched) pairs are softly down-weighted.
        W = torch.ones_like(S2)

        def fun(qq):
            p = torch.tensor(qq, dtype=torch.float64, device=dev, requires_grad=True)
            tx, ty, ls, an, ang = p[0], p[1], p[2], p[3], p[4]
            ca, sa, sc = torch.cos(ang), torch.sin(ang), torch.exp(ls)
            u, v = (XR - c) * (1 + an), (YR - c) * (1 - an)
            xp = sc * (ca * u - sa * v) + c + tx
            yp = sc * (sa * u + ca * v) + c + ty
            e = (W * torch.exp(-((xp - XM) ** 2 + (yp - YM) ** 2) / (2 * S2))).sum()
            e.backward()
            return -float(e.detach()), -p.grad.detach().cpu().numpy()
        q = minimize(fun, q, jac=True, method='L-BFGS-B', bounds=bounds, options={'maxiter': 300, 'ftol': 1e-12}).x
    return A_from_center_params(q, cs), npair
