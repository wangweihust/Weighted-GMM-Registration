# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Classic point pairing: coarse candidates -> same-frame candidate pairs (radius 3 px)
-> RANSAC similarity (OpenCV estimateAffinePartial2D, threshold 0.5 px)
-> iterative same-frame mutual-nearest-neighbour pairing with shrinking radius
   (1.5, 1.0, 0.7 px) and IRLS-Huber least squares of a similarity transform.
The candidate with the most final pairs wins.
"""
from __future__ import annotations

import numpy as np

DEFAULT_PAIRING = dict(radius=1.0, init_radius=3.0, ransac_thr=0.5)


def frame_pairs(ref, mov, A, g0, g1, radius, return_frames=False):
    """Mutual nearest neighbours between A(ref) and mov within `radius`, same frame only."""
    from scipy.spatial import cKDTree
    OFF = 1.0e4
    mr = (ref['frame'] >= g0) & (ref['frame'] < g1); mm = (mov['frame'] >= g0) & (mov['frame'] < g1)
    if mr.sum() < 3 or mm.sum() < 3:
        return (np.zeros((0, 2)), np.zeros((0, 2))) + ((np.zeros(0, int),) if return_frames else ())
    xr, yr, fr = ref['x'][mr], ref['y'][mr], ref['frame'][mr].astype(np.float64)
    xm, ym, fm = mov['x'][mm], mov['y'][mm], mov['frame'][mm].astype(np.float64)
    X = A[0, 0] * xr + A[0, 1] * yr + A[0, 2]; Y = A[1, 0] * xr + A[1, 1] * yr + A[1, 2]
    tm_ = cKDTree(np.c_[xm + fm * OFF, ym]); tr_ = cKDTree(np.c_[X + fr * OFF, Y])
    d1, j = tm_.query(np.c_[X + fr * OFF, Y], distance_upper_bound=radius)
    d2, k = tr_.query(np.c_[xm + fm * OFF, ym], distance_upper_bound=radius)
    ok = np.nonzero(np.isfinite(d1))[0]
    ok = ok[k[j[ok]] == ok]                                  # mutual nearest neighbours
    if return_frames:
        return np.c_[xr[ok], yr[ok]], np.c_[xm[j[ok]], ym[j[ok]]], fr[ok].astype(int)
    return np.c_[xr[ok], yr[ok]], np.c_[xm[j[ok]], ym[j[ok]]]


def fit_similarity(pr, pm, iters=6, delta=0.3):
    """IRLS-Huber least squares of pm = [[a,-b],[b,a]] pr + t. Returns 2 x 3."""
    x, y = pr[:, 0], pr[:, 1]; X, Y = pm[:, 0], pm[:, 1]
    o, z = np.ones_like(x), np.zeros_like(x)
    M = np.concatenate([np.stack([x, -y, o, z], 1), np.stack([y, x, z, o], 1)])
    b = np.concatenate([X, Y])
    w = np.ones(len(x))
    q = None
    for _ in range(iters):
        W = np.concatenate([w, w])
        q = np.linalg.lstsq(M * W[:, None] ** 0.5, b * W ** 0.5, rcond=None)[0]
        r = np.hypot(M[:len(x)] @ q - X, M[len(x):] @ q - Y)
        w = np.minimum(1.0, delta / np.maximum(r, 1e-12))
    a, bb, tx, ty = q
    return np.array([[a, -bb, tx], [bb, a, ty]])


def pair_refine(ref, mov, A, g0, g1, radii=(1.5, 1.0, 0.7), min_pairs=20):
    npair = 0
    for r in radii:
        pr, pm = frame_pairs(ref, mov, A, g0, g1, r)
        if len(pr) < min_pairs:
            break
        A = fit_similarity(pr, pm); npair = len(pr)
    return A, npair


def robust_group_fit(ref, mov, inits, g0, g1, pp=None, cv2=None):
    """inits: [(name, A 2x3), ...]. Returns (A, final number of pairs, name of the winning init)."""
    pp = dict(DEFAULT_PAIRING, **(pp or {}))
    best = None
    radii = (pp['radius'] * 1.5, pp['radius'], pp['radius'] * 0.7)
    for name, A0 in inits:
        A = np.asarray(A0, np.float64)
        pr, pm = frame_pairs(ref, mov, A, g0, g1, pp['init_radius'])
        if cv2 is not None and len(pr) >= 3:
            M, inl = cv2.estimateAffinePartial2D(pr.astype(np.float32), pm.astype(np.float32), method=cv2.RANSAC,
                                                 ransacReprojThreshold=pp['ransac_thr'], maxIters=2000, confidence=0.999)
            if M is not None:
                A = M.astype(np.float64)
        A, _ = pair_refine(ref, mov, A, g0, g1, radii)
        score = len(frame_pairs(ref, mov, A, g0, g1, radii[-1])[0])
        if best is None or score > best[1]:
            best = (A, score, name)
    return best


def classic_pairing(ref, mov, frames, A_translation, A_global, cv2_module=None):
    """Classic registration from the two coarse candidates. Returns (A 2x3, n_pairs)."""
    if cv2_module is None:
        import cv2 as cv2_module
    inits = [('translation', A_translation)]
    if min(len(ref['x']), len(mov['x'])) >= 3:
        inits.append(('global', A_global))
    A, n, _ = robust_group_fit(ref, mov, inits, 0, frames, None, cv2_module)
    return np.asarray(A, np.float64), n
