# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Single-molecule detection and localization used by classic pairing and by the GMM.

Detection: the photon image is smoothed with a 7-tap Gaussian (sigma = 1 px); local maxima
in a 5 x 5 window above  median + k * MAD  (k = 3 by default) are candidates.
Fitting: 11 x 11 px ROI, integrated 2D Gaussian (x, y, N, bg, sigma_x, sigma_y), Poisson
maximum likelihood with Levenberg-Marquardt (40 iterations, float64).
Output: point cloud dict(frame, x, y, sx, sy, N, bg) in pixel coordinates of the image.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _model_jac(th, g):
    x0, y0, I, bg, sx, sy = th.unbind(-1)
    c = 1.0 / math.sqrt(2 * math.pi)

    def comp(cen, s):
        a = (g[None] - 0.5 - cen[:, None]) / s[:, None]
        b = (g[None] + 0.5 - cen[:, None]) / s[:, None]
        P = 0.5 * (torch.erf(b / math.sqrt(2)) - torch.erf(a / math.sqrt(2)))
        pa, pb = c * torch.exp(-a * a / 2), c * torch.exp(-b * b / 2)
        return P, (pa - pb) / s[:, None], (a * pa - b * pb) / s[:, None]
    Px, dPx, sPx = comp(x0, sx)
    Py, dPy, sPy = comp(y0, sy)
    PP = Py[:, :, None] * Px[:, None, :]
    mu = bg[:, None, None] + I[:, None, None] * PP
    Ii = I[:, None, None]
    J = torch.stack([Ii * Py[:, :, None] * dPx[:, None, :], Ii * dPy[:, :, None] * Px[:, None, :], PP,
                     torch.ones_like(PP), Ii * Py[:, :, None] * sPx[:, None, :],
                     Ii * sPy[:, :, None] * Px[:, None, :]], 1)
    return mu.flatten(1), J.flatten(2)


def fit_gauss_mle(rois, iters=40, dtype=torch.float64):
    """rois (M, k, k) in photo-electrons (approximately Poisson).
    Returns params (M, 6) = [x, y, N, bg, sx, sy] in ROI coordinates and a validity mask."""
    M, k, _ = rois.shape
    r = (k - 1) / 2
    g = torch.arange(k, device=rois.device, dtype=dtype)
    y = rois.to(dtype).flatten(1).clamp_min(0)
    bg0 = rois.to(dtype).flatten(1).quantile(0.2, dim=1).clamp_min(0.1)
    I0 = (y - bg0[:, None]).clamp_min(0).sum(1).clamp_min(1.0)
    th = torch.stack([torch.full_like(bg0, r), torch.full_like(bg0, r), I0, bg0,
                      torch.full_like(bg0, 1.3), torch.full_like(bg0, 1.3)], -1)

    def nll(t):
        mu, _ = _model_jac(t, g)
        mu = mu.clamp_min(1e-6)
        return (mu - y * mu.log()).sum(1)
    lam = torch.full((M,), 1e-2, dtype=dtype, device=rois.device)
    cur = nll(th)
    lo = torch.tensor([0.0, 0.0, 1.0, 1e-3, 0.5, 0.5], dtype=dtype, device=rois.device)
    hi = torch.tensor([k - 1.0, k - 1.0, 1e9, 1e9, 5.0, 5.0], dtype=dtype, device=rois.device)
    for _ in range(iters):
        mu, J = _model_jac(th, g)
        mu = mu.clamp_min(1e-6)
        grad = (J * (1 - y / mu)[:, None, :]).sum(-1)
        Hm = torch.einsum('mak,mbk->mab', J / mu[:, None, :], J)
        Hd = Hm + lam[:, None, None] * torch.diag_embed(torch.diagonal(Hm, dim1=1, dim2=2)) \
            + 1e-9 * torch.eye(6, dtype=dtype, device=rois.device)
        step = torch.linalg.solve(Hd, -grad[..., None])[..., 0]
        new = torch.max(torch.min(th + step, hi), lo)
        nn_ = nll(new)
        better = nn_ < cur
        th = torch.where(better[:, None], new, th)
        cur = torch.where(better, nn_, cur)
        lam = torch.where(better, lam * 0.3, lam * 10).clamp(1e-6, 1e6)
    ok = ((th[:, 0] - r).abs() < 2) & ((th[:, 1] - r).abs() < 2) & (th[:, 4] < 4.5) & (th[:, 5] < 4.5)
    return th, ok


def localize_stack(stack, device='cpu', k_sigma=3.0, roi=11, sigma_lim=(0.6, 5.0), chunk=200,
                   baseline=0.0, e_per_adu=1.0):
    """Detect and fit all frames of one channel. stack: (F, H, W) in ADU; photo-electrons
    = (ADU - baseline) * e_per_adu (simulations: baseline 0, 1 e-/ADU).
    Returns dict(frame, x, y, sx, sy, N, bg) as numpy arrays."""
    dev = torch.device(device)
    n, H, W = stack.shape
    half = roi // 2
    g = torch.arange(-3, 4, dtype=torch.float32, device=dev)
    k1 = torch.exp(-g ** 2 / 2); k1 = (k1 / k1.sum())
    out = dict(frame=[], x=[], y=[], sx=[], sy=[], N=[], bg=[])
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        adu = torch.from_numpy(np.asarray(stack[a:b], np.float32)).to(dev)
        ph = ((adu - baseline) * e_per_adu).clamp_min(0)
        sm = F.conv2d(F.pad(ph[:, None], (3, 3, 0, 0), mode='reflect'), k1.view(1, 1, 1, 7))
        sm = F.conv2d(F.pad(sm, (0, 0, 3, 3), mode='reflect'), k1.view(1, 1, 7, 1))[:, 0]
        flat = sm.flatten(1)
        med = flat.median(1).values
        mad = (flat - med[:, None]).abs().median(1).values * 1.4826
        thr = (med + k_sigma * mad.clamp_min(1e-3))[:, None, None]
        pk = (sm == F.max_pool2d(sm[:, None], 5, 1, 2)[:, 0]) & (sm > thr)
        pk[:, :half] = False; pk[:, -half:] = False; pk[:, :, :half] = False; pk[:, :, -half:] = False
        t, y, x = pk.nonzero(as_tuple=True)
        if t.numel():
            off = torch.arange(-half, half + 1, device=dev)
            rois_ph = ph[t[:, None, None], (y[:, None] + off)[:, :, None], (x[:, None] + off)[:, None, :]]
            th, ok = fit_gauss_mle(rois_ph)
            th, ok = th.cpu(), ok.cpu()
            fx, fy, sx, sy = th[:, 0].float(), th[:, 1].float(), th[:, 4].float(), th[:, 5].float()
            fN, fb = th[:, 2].float(), th[:, 3].float()
            ok = ok & (sx >= sigma_lim[0]) & (sx <= sigma_lim[1]) & (sy >= sigma_lim[0]) & (sy <= sigma_lim[1])
            gx = x.cpu().float() - half + fx
            gy = y.cpu().float() - half + fy
            ok = ok & (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
            out['frame'].append((t.cpu()[ok] + a).numpy()); out['x'].append(gx[ok].numpy())
            out['y'].append(gy[ok].numpy()); out['sx'].append(sx[ok].numpy()); out['sy'].append(sy[ok].numpy())
            out['N'].append(fN[ok].numpy()); out['bg'].append(fb[ok].numpy())
    cat = lambda L: np.concatenate(L) if L else np.zeros(0, np.float32)
    return {k: cat(v) for k, v in out.items()}
