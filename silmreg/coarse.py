# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Coarse registration from the two point clouds (no manual step in the simulations).

1. Translation: phase correlation of the 2D histograms (1 px bins) of the reference and the
   moving point clouds -> integer shift.
2. Global similarity search: the reference cloud is rotated and scaled about the FOV centre
   over a small grid (default +-3 deg in 1 deg steps, scale 0.97-1.03 in 1 % steps); for each
   candidate the histograms are phase-correlated and the highest peak (with its shift) is kept.

All transforms map reference coordinates to moving coordinates (2 x 3).
"""
from __future__ import annotations

import math

import numpy as np


def sim_about_center(angle_deg, scale, cs):
    """Rotation + isotropic scale about the FOV centre (reference -> moving), 2 x 3."""
    c = (cs - 1) / 2.0
    a = math.radians(angle_deg)
    R = scale * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.c_[R, np.array([c, c]) - R @ np.array([c, c])]


def hist_shift(ref, mov, g0, g1, cs):
    """Integer translation (mov ~ ref + d) by phase correlation of the 2D point histograms."""
    def hist(c):
        m = (c['frame'] >= g0) & (c['frame'] < g1)
        h, _, _ = np.histogram2d(c['y'][m], c['x'][m], bins=cs, range=[[0, cs], [0, cs]])
        return h - h.mean()
    Fr = np.fft.fft2(hist(ref)); Fm = np.fft.fft2(hist(mov))
    c = Fm * np.conj(Fr)
    corr = np.real(np.fft.ifft2(c / (np.abs(c) + 1e-9)))
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    return (px - cs if px > cs // 2 else px), (py - cs if py > cs // 2 else py)


def _cloud_hist(c, g0, g1, cs, A=None):
    m = (c['frame'] >= g0) & (c['frame'] < g1)
    x, y = c['x'][m], c['y'][m]
    if A is not None:
        x, y = A[0, 0] * x + A[0, 1] * y + A[0, 2], A[1, 0] * x + A[1, 1] * y + A[1, 2]
    h, _, _ = np.histogram2d(y, x, bins=cs, range=[[0, cs], [0, cs]])
    return h - h.mean()


def global_similarity_search(ref, mov, g0, g1, cs, rot_deg=3.0, scale_lo=0.97, scale_hi=1.03,
                             rot_step=1.0, scale_step=0.01):
    """Returns (A 2 x 3, correlation peak) of the best (angle, scale, shift) candidate."""
    Fm = np.fft.fft2(_cloud_hist(mov, g0, g1, cs))
    angs = np.arange(-rot_deg, rot_deg + 1e-9, rot_step) if rot_deg > 0 else np.array([0.0])
    if scale_hi > scale_lo:
        scs = np.exp(np.arange(np.log(scale_lo), np.log(scale_hi) + 1e-9, np.log1p(scale_step)))
    else:
        scs = np.array([1.0])
    best = None
    for a in angs:
        for sc in scs:
            S = sim_about_center(a, sc, cs)
            Fr = np.fft.fft2(_cloud_hist(ref, g0, g1, cs, S))
            cp = Fm * np.conj(Fr)
            corr = np.real(np.fft.ifft2(cp / (np.abs(cp) + 1e-9)))
            k = int(np.argmax(corr)); peak = float(corr.flat[k])
            if best is None or peak > best[1]:
                py, px = np.unravel_index(k, corr.shape)
                dx = px - cs if px > cs // 2 else px; dy = py - cs if py > cs // 2 else py
                best = (np.c_[S[:, :2], S[:, 2] + [dx, dy]], peak)
    return best


def coarse_registration(ref, mov, frames, cs, rot_deg=3.0, scale_lo=0.97, scale_hi=1.03):
    """Returns (A_translation, A_global). A_global falls back to the translation when a
    cloud has fewer than 3 points."""
    dx, dy = hist_shift(ref, mov, 0, frames, cs)
    A_t = np.array([[1., 0., dx], [0., 1., dy]])
    if min(len(ref['x']), len(mov['x'])) >= 3:
        A_g = np.asarray(global_similarity_search(ref, mov, 0, frames, cs, rot_deg, scale_lo, scale_hi)[0], np.float64)
    else:
        A_g = A_t.copy()
    return A_t, A_g
