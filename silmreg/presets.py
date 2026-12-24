# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
The simulated conditions of the manuscript, with the seeds that produced its results.

Every repetition r of condition index si used
    molecules + true transforms : np.random.default_rng([seed, mol_key, r])
    image noise                 : np.random.default_rng([seed, noise_key, r, 1])
with seed = 20261211, mol_key = noise_key = si, except the modulation-depth series
(mol_key = 999 for every m, so that only the split of photons between channels changes).
Medium condition: 10-20 molecules/frame, 800-1500 photons/molecule, m = 0.9,
background 10-50 photons/px, PSF sigma 1.0-1.5 px, Poisson + 1.5 e- read noise, 200 frames.
"""
from __future__ import annotations

from .simulation import Condition

PAPER_SEED = 20261211
MEDIUM = Condition()


def paper_presets():
    """List of (label, Condition, mol_key, noise_key); index in the list = si of the paper."""
    out = []
    si = 0
    for lo, hi in ((2, 5), (5, 10), (10, 20), (20, 40), (40, 80)):
        star = '*' if lo >= 20 else ''
        c = Condition(molecules=(lo, hi), close_pair_fraction=0.3 if lo >= 20 else 0.0)
        out.append((f'密度 {lo}-{hi} 个/帧{star}', c, si, si)); si += 1
    for lo, hi in ((300, 600), (500, 1000), (800, 1500), (1500, 3000), (3000, 6000)):
        c = Condition(photons=(float(lo), float(hi)))
        out.append((f'光子数 {lo}-{hi}', c, si, si)); si += 1
    for m in (0.5, 0.7, 0.9):
        out.append((f'调制深度 m = {m}', Condition(m=m), 999, si)); si += 1
    for bg in (10., 30., 100., 200., 400., 800.):
        c = Condition(background=(bg, bg), camera='scmos', read_noise=1.6)
        out.append((f'sCMOS 背景 {bg:g} 光子/像素（读噪中位数 1.6 e⁻）', c, si, si)); si += 1
    for rd in (1., 2., 4., 8., 12., 16.):
        c = Condition(background=(30., 30.), camera='scmos', read_noise=rd)
        out.append((f'sCMOS 读出噪声 {rd:g} e⁻（背景 30 光子/像素）', c, si, si)); si += 1
    return out


# Table 1 rows of the manuscript: index into paper_presets()
TABLE1_ROWS = [1, 2, 4, 6, 7, 9, 10, 11, 12]
