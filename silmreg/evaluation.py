# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
x, y, z localization error of isolated molecules after registration.

For every simulated repetition (method independent):
  * isolated molecules: no other molecule within 4 px in the same frame, >= 6 px from the edges;
  * per-channel fit of x, y, amplitude and background of an integrated Gaussian of known sigma
    in a 7 x 7 px patch (start: the true position in that channel).
For every set of transforms A (estimated by a method, or the true transforms):
  * x, y: the three channel positions are mapped to the reference FOV with A^-1 and fused
    with photon weights; error = fused - true position;
  * z: fixed-position photometry (least-squares amplitude of the Gaussian at A(r) in each
    channel) and three-phase demodulation, z = 240 nm * phase / 2 pi; errors wrapped to
    +-120 nm.
Reported: total errors against the truth, and the part caused by the registration
(result with A minus result with the true transforms).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import erf as _erf

from .simulation import SIZE, PIX_NM, PERIOD_NM, PHIS, REF, apply_A, inv_apply


def select_isolated(mols, min_dist=4.0, edge=6.0):
    keep = np.zeros(len(mols), bool)
    for f in np.unique(mols[:, 0]):
        idx = np.where(mols[:, 0] == f)[0]
        p = mols[idx, 1:3]
        d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)) + np.eye(len(idx)) * 1e9
        ok = (d.min(1) > min_dist) & (p.min(1) > edge) & (p.max(1) < SIZE - 1 - edge)
        keep[idx[ok]] = True
    return mols[keep]


def photometry(img_stack, frames, pos, sig, half=3):
    """Least-squares amplitude (+ constant background) of an integrated Gaussian of known
    sigma at a fixed position."""
    n = len(frames)
    amp = np.full(n, np.nan)
    if n == 0:
        return amp
    cx = np.round(pos[:, 0]).astype(int)
    cy = np.round(pos[:, 1]).astype(int)
    ok = np.where((cx >= half) & (cx < SIZE - half) & (cy >= half) & (cy < SIZE - half))[0]
    if len(ok) == 0:
        return amp
    o = np.arange(-half, half + 1)
    xs = cx[ok, None] + o[None]
    ys = cy[ok, None] + o[None]
    fr = frames[ok].astype(int)
    patch = img_stack[fr[:, None, None], ys[:, :, None], xs[:, None, :]].astype(np.float64)
    r2 = (sig[ok] * math.sqrt(2))[:, None]
    gx = 0.5 * (_erf((xs + 0.5 - pos[ok, 0, None]) / r2) - _erf((xs - 0.5 - pos[ok, 0, None]) / r2))
    gy = 0.5 * (_erf((ys + 0.5 - pos[ok, 1, None]) / r2) - _erf((ys - 0.5 - pos[ok, 1, None]) / r2))
    g = (gy[:, :, None] * gx[:, None, :]).reshape(len(ok), -1)
    p = patch.reshape(len(ok), -1)
    N = g.shape[1]
    sg, sp, sgg, sgp = g.sum(1), p.sum(1), (g * g).sum(1), (g * p).sum(1)
    amp[ok] = (N * sgp - sg * sp) / (N * sgg - sg ** 2)
    return amp


def _gx(xs, x0, r):
    return 0.5 * (_erf((xs + 0.5 - x0) / r) - _erf((xs - 0.5 - x0) / r))


def _dgx(xs, x0, r):
    return -(np.exp(-((xs + 0.5 - x0) / r) ** 2) - np.exp(-((xs - 0.5 - x0) / r) ** 2)) / (math.sqrt(math.pi) * r)


def fit_positions(img_stack, frames, pos0, sig, half=3, iters=12):
    """Least-squares fit of x, y, amplitude, background (known sigma) in a (2 half + 1)^2 patch
    centred on round(pos0). Returns positions (n, 2) (NaN where the fit failed) and amplitudes."""
    n = len(frames)
    P = np.full((n, 2), np.nan)
    amp = np.full(n, np.nan)
    if n == 0:
        return P, amp
    cx = np.round(pos0[:, 0]).astype(int)
    cy = np.round(pos0[:, 1]).astype(int)
    ok = np.where((cx >= half) & (cx < SIZE - half) & (cy >= half) & (cy < SIZE - half))[0]
    if len(ok) == 0:
        return P, amp
    o = np.arange(-half, half + 1)
    xs = (cx[ok, None] + o[None]).astype(np.float64)
    ys = (cy[ok, None] + o[None]).astype(np.float64)
    fr = frames[ok].astype(int)
    img = img_stack[fr[:, None, None], ys.astype(int)[:, :, None], xs.astype(int)[:, None, :]].astype(np.float64)
    r = (sig[ok] * math.sqrt(2))[:, None]
    b = np.minimum(img[:, 0, :].mean(1), img[:, -1, :].mean(1))
    wimg = np.clip(img - b[:, None, None], 0, None)
    tot = wimg.sum((1, 2)) + 1e-9
    x0 = (wimg.sum(1) * xs).sum(1) / tot
    y0 = (wimg.sum(2) * ys).sum(1) / tot
    A = np.maximum(img.sum((1, 2)) - b * img[0].size, 1.0)
    for _ in range(iters):
        gx, gy = _gx(xs, x0[:, None], r), _gx(ys, y0[:, None], r)
        dgx, dgy = _dgx(xs, x0[:, None], r), _dgx(ys, y0[:, None], r)
        g = gy[:, :, None] * gx[:, None, :]
        J = np.stack([A[:, None, None] * gy[:, :, None] * dgx[:, None, :],
                      A[:, None, None] * dgy[:, :, None] * gx[:, None, :],
                      g, np.ones_like(g)], -1).reshape(len(ok), -1, 4)
        res = (img - (A[:, None, None] * g + b[:, None, None])).reshape(len(ok), -1)
        JtJ = np.einsum('nki,nkj->nij', J, J) + np.eye(4) * 1e-9
        step = np.linalg.solve(JtJ, np.einsum('nki,nk->ni', J, res)[..., None])[..., 0]
        step[:, :2] = np.clip(step[:, :2], -1.0, 1.0)
        x0, y0, A, b = x0 + step[:, 0], y0 + step[:, 1], A + step[:, 2], b + step[:, 3]
    good = (np.abs(x0 - cx[ok]) <= half) & (np.abs(y0 - cy[ok]) <= half) & (A > 0)
    P[ok[good], 0], P[ok[good], 1], amp[ok[good]] = x0[good], y0[good], A[good]
    return P, amp


def channel_fits(stacks, iso, A_true):
    fr, pr, sg = iso[:, 0], iso[:, 1:3], iso[:, 4]
    return [fit_positions(stacks[k], fr, pr if k == REF else apply_A(A_true[k], pr), sg) for k in range(3)]


def fused_xy(fits, A):
    """Photon-weighted x/y of each isolated molecule in reference coordinates (NaN if no channel fit)."""
    P = np.stack([fits[k][0] if k == REF else inv_apply(A[k], fits[k][0]) for k in range(3)], 1)
    w = np.stack([np.clip(fits[k][1], 0, None) for k in range(3)], 1)
    w = np.where(np.isfinite(P[..., 0]), np.nan_to_num(w), 0.0)
    out = np.full((len(P), 2), np.nan)
    ok = w.sum(1) > 0
    out[ok] = (np.nan_to_num(P) * w[..., None]).sum(1)[ok] / w.sum(1)[ok, None]
    return out


def fit_z(amps):
    th = np.arctan2((amps * np.sin(PHIS)).sum(-1), -(amps * np.cos(PHIS)).sum(-1))
    return np.mod(th, 2 * np.pi) * PERIOD_NM / (2 * np.pi)


def wrap(dz):
    return (dz + PERIOD_NM / 2) % PERIOD_NM - PERIOD_NM / 2


def z_for_transforms(stacks, iso, A):
    fr, pr, sg = iso[:, 0], iso[:, 1:3], iso[:, 4]
    amps = np.stack([photometry(stacks[k], fr, pr if k == REF else apply_A(A[k], pr), sg) for k in range(3)], 1)
    return fit_z(amps)


class XYZEvaluator:
    """Prepared once per simulated repetition; `errors(A)` gives per-molecule errors (nm)."""

    def __init__(self, stacks, mols, A_true):
        self.stacks = stacks
        self.iso = select_isolated(mols)
        self.A_true = A_true
        self.fits = channel_fits(stacks, self.iso, A_true)
        self.xy0 = fused_xy(self.fits, A_true)
        self.z0 = z_for_transforms(stacks, self.iso, A_true)

    def errors(self, A):
        """A: {0: A1, 1: I, 2: A3} (reference -> moving). Returns dict of per-molecule arrays (nm):
        ex, ey (total x, y error), gx, gy (x, y change caused by the registration),
        ez (total z error), dz (z change caused by the registration)."""
        A = {0: A[0], 1: self.A_true[1], 2: A[2]}
        xy = fused_xy(self.fits, A)
        okx = np.isfinite(xy[:, 0]) & np.isfinite(self.xy0[:, 0])
        e = (xy[okx] - self.iso[okx, 1:3]) * PIX_NM
        g = (xy[okx] - self.xy0[okx]) * PIX_NM
        zm = z_for_transforms(self.stacks, self.iso, A)
        okz = np.isfinite(zm) & np.isfinite(self.z0)
        ez = wrap(zm[okz] - self.iso[okz, 3])
        dz = wrap(zm[okz] - self.z0[okz])
        return dict(ex=e[:, 0], ey=e[:, 1], gx=g[:, 0], gy=g[:, 1], ez=ez, dz=dz)


def rms(v):
    v = np.asarray(v, np.float64)
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else float('nan')
