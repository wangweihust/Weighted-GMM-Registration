# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
SiLM-like three-FOV image simulation.

Image model (identical to the manuscript's simulations):
  * three channels (FOV1, FOV2 = reference, FOV3), 128 x 128 px, 133.33 nm/px;
  * the photons of each molecule are split between channels as
        N_k = N_t / 3 * [1 - m cos(2 pi z / 240 nm + phi_k)],  phi_k = 0, 2pi/3, 4pi/3;
  * integrated 2D Gaussian PSF, sigma drawn per molecule;
  * constant background per channel and frame;
  * camera: 'simple' = Poisson + Gaussian read noise (e-),
            'scmos'  = Poisson + per-pixel read-noise map (log-normal around the median),
                       per-pixel offset and 0.1 % hot pixels (fixed pattern, seeded);
  * true transforms (reference -> moving): similarity transforms about the FOV centre.

The random draws are made in exactly the same order as in the code that produced the
manuscript's figures and tables, so the same seeds give the same images.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import numpy as np
from scipy.special import erf as _erf

SIZE = 128                       # the networks were trained on 128 x 128 px
C = (SIZE - 1) / 2.0
PIX_NM = 133.33
PERIOD_NM = 240.0
PHIS = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])   # FOV1, FOV2 (reference), FOV3
REF = 1
MOVING = (0, 2)


@dataclass
class Condition:
    """One imaging condition. Ranges are (min, max), drawn uniformly."""
    frames: int = 200                       # frames per registration estimate
    molecules: tuple = (10, 20)             # molecules per frame (integer, uniform)
    photons: tuple = (800., 1500.)          # total photons per molecule (all three channels)
    m: float = 0.9                          # modulation depth
    background: tuple = (10., 50.)          # photons / px / channel
    psf_sigma: tuple = (1.0, 1.5)           # px
    close_pair_fraction: float = 0.0        # fraction of molecules placed 0.5-2.5 px from another
    camera: str = 'simple'                  # 'simple' or 'scmos'
    read_noise: float = 1.5                 # e- (sCMOS: median of the per-pixel map)
    max_shift_px: float = 1.5               # true transform: translation uniform in +-max_shift
    rot_sd_deg: float = 0.2                 # true transform: rotation, normal sd
    scale_sd: float = 0.002                 # true transform: log-scale, normal sd

    def to_dict(self):
        d = asdict(self)
        d['molecules'] = list(self.molecules); d['photons'] = list(self.photons)
        d['background'] = list(self.background); d['psf_sigma'] = list(self.psf_sigma)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for k in ('molecules', 'photons', 'background', 'psf_sigma'):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ------------------------------------------------------------------ transforms
def A_center(tx, ty, log_scale, aniso, angle):
    """2 x 3 affine (reference -> moving) about the FOV centre."""
    s, ca, sa = math.exp(log_scale), math.cos(angle), math.sin(angle)
    L = s * np.array([[ca, -sa], [sa, ca]]) @ np.diag([1 + aniso, 1 - aniso])
    return np.c_[L, np.array([C + tx, C + ty]) - L @ np.array([C, C])]


def random_truth(rng, max_shift=1.5, rot_sd_deg=0.2, scale_sd=0.002):
    return A_center(rng.uniform(-max_shift, max_shift), rng.uniform(-max_shift, max_shift),
                    rng.normal(0, scale_sd), 0.0, math.radians(rng.normal(0, rot_sd_deg)))


def apply_A(A, p):
    return p @ A[:, :2].T + A[:, 2]


def inv_apply(A, p):
    L, t = A[:, :2], A[:, 2]
    return (p - t) @ np.linalg.inv(L).T


def true_transforms(rng_mol, cond: Condition):
    """{0: A1, 1: identity, 2: A3}; drawn from rng_mol before the molecules."""
    kw = dict(max_shift=cond.max_shift_px, rot_sd_deg=cond.rot_sd_deg, scale_sd=cond.scale_sd)
    return {0: random_truth(rng_mol, **kw), 1: A_center(0, 0, 0, 0, 0), 2: random_truth(rng_mol, **kw)}


# ------------------------------------------------------------------ camera
def scmos_maps(read_median, seed=20261211):
    rng = np.random.default_rng(seed)
    maps = []
    for _ in range(3):
        rel = np.exp(rng.normal(0, 0.45, (SIZE, SIZE)))
        noisy = rng.random((SIZE, SIZE)) < 0.005
        rel[noisy] = rng.uniform(5.0, 20.0, noisy.sum())
        offset = rng.normal(0, 2.0, (SIZE, SIZE))
        hot = np.zeros((SIZE, SIZE))
        hm = rng.random((SIZE, SIZE)) < 0.001
        hot[hm] = rng.uniform(20.0, 300.0, hm.sum())
        maps.append(dict(read=read_median * rel, offset=offset, hot=hot))
    return maps


# ------------------------------------------------------------------ rendering
def render(x, y, N, s):
    """Sum of integrated Gaussians on the 128 x 128 grid (pixel centres at integers)."""
    if len(x) == 0:
        return np.zeros((SIZE, SIZE))
    xs = np.arange(SIZE)
    r2 = (s * math.sqrt(2))[:, None]
    ex = 0.5 * (_erf((xs + 0.5 - x[:, None]) / r2) - _erf((xs - 0.5 - x[:, None]) / r2))
    ey = 0.5 * (_erf((xs + 0.5 - y[:, None]) / r2) - _erf((xs - 0.5 - y[:, None]) / r2))
    return np.einsum('e,ey,ex->yx', N, ey, ex)


def simulate(rng_mol, rng_noise, A_true, cond: Condition):
    """Returns stacks (3, F, 128, 128) float32 in photo-electrons and the molecule list
    (frame, x_ref, y_ref, z_nm, sigma_px). Molecules come from rng_mol only and noise from
    rng_noise only, so changing only m keeps exactly the same molecules."""
    F, D, m, Nt = cond.frames, cond.molecules, cond.m, cond.photons
    bg, psf, pair_frac, read_noise = cond.background, cond.psf_sigma, cond.close_pair_fraction, cond.read_noise
    margin = 4.0
    area = ((SIZE + 2 * margin) / SIZE) ** 2
    maps = scmos_maps(read_noise) if cond.camera == 'scmos' else None
    stacks = np.zeros((3, F, SIZE, SIZE), np.float32)
    mols = []
    for f in range(F):
        n = int(round(rng_mol.integers(D[0], D[1] + 1) * area))
        p2 = rng_mol.uniform(-margin, SIZE - 1 + margin, (n, 2))
        if pair_frac > 0 and n > 1:
            k = rng_mol.random(n) < pair_frac
            k[0] = False
            src = rng_mol.integers(0, n, n)
            ang = rng_mol.uniform(0, 2 * np.pi, n)
            dist = rng_mol.uniform(0.5, 2.5, n)
            p2[k] = p2[src[k]] + np.c_[np.cos(ang[k]), np.sin(ang[k])] * dist[k, None]
        z = rng_mol.uniform(0, PERIOD_NM, n)
        Ntot = rng_mol.uniform(*Nt, n)
        sg = rng_mol.uniform(*psf, n)
        bgs = rng_mol.uniform(*bg, 3)
        for i in range(n):
            mols.append((f, p2[i, 0], p2[i, 1], z[i], sg[i]))
        for kch in range(3):
            pk = p2 if kch == REF else apply_A(A_true[kch], p2)
            Nk = Ntot / 3 * (1 - m * np.cos(2 * np.pi * z / PERIOD_NM + PHIS[kch]))
            mu = render(pk[:, 0], pk[:, 1], Nk, sg) + bgs[kch]
            if maps is None:
                stacks[kch, f] = rng_noise.poisson(mu) + rng_noise.normal(0, read_noise, mu.shape)
            else:
                cm = maps[kch]
                stacks[kch, f] = rng_noise.poisson(mu + cm['hot']) + cm['offset'] + \
                    rng_noise.normal(0, 1, mu.shape) * cm['read']
    return stacks, np.array(mols, dtype=np.float64).reshape(-1, 5)


def tre_nm(A_est, A_true, n=16):
    """Target registration error: RMS over an n x n grid covering the FOV of |A_est(p) - A_true(p)|."""
    g = np.stack(np.meshgrid(np.linspace(0, SIZE - 1, n), np.linspace(0, SIZE - 1, n)), -1).reshape(-1, 2)
    d = apply_A(A_est, g) - apply_A(A_true, g)
    return float(np.sqrt((d ** 2).sum(1).mean())) * PIX_NM
