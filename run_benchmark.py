#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Command-line version of the simulation benchmark (the UI calls the same functions).

Examples
  # medium condition of the manuscript, all four methods, 20 repetitions, GPU
  python run_benchmark.py --preset 2 --reps 20 --out results/medium

  # custom condition
  python run_benchmark.py --methods pairs,gmm --frames 200 --molecules 10 20 --photons 800 1500 ^
         --m 0.9 --background 10 50 --read-noise 1.5 --reps 20 --out results/custom

  # x, y, z error for known registration errors (earlier version of the manuscript; see tools/reg_error_vs_z_merged.py for Fig. 5)
  python run_benchmark.py --reg-error --reps 20 --out results/reg_error

  python run_benchmark.py --list-presets
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from silmreg import simulation as S  # noqa: E402
from silmreg.benchmark import RunSettings, run_benchmark, run_reg_error_sweep, D_LIST_NM  # noqa: E402
from silmreg.presets import paper_presets, PAPER_SEED  # noqa: E402


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8', errors='replace')
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list-presets', action='store_true')
    ap.add_argument('--preset', type=int, default=None, help='index from --list-presets (sets condition and seeds)')
    ap.add_argument('--methods', default='pairs,gmm,network,network200')
    ap.add_argument('--frames', type=int)
    ap.add_argument('--molecules', type=int, nargs=2)
    ap.add_argument('--photons', type=float, nargs=2)
    ap.add_argument('--m', type=float)
    ap.add_argument('--background', type=float, nargs=2)
    ap.add_argument('--read-noise', type=float)
    ap.add_argument('--camera', choices=['simple', 'scmos'])
    ap.add_argument('--psf', type=float, nargs=2)
    ap.add_argument('--close-pairs', type=float)
    ap.add_argument('--max-shift', type=float)
    ap.add_argument('--rot-sd', type=float)
    ap.add_argument('--scale-sd', type=float)
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--seed', type=int, default=PAPER_SEED)
    ap.add_argument('--mol-key', type=int, default=None)
    ap.add_argument('--noise-key', type=int, default=None)
    ap.add_argument('--gmm-init', choices=['coarse', 'pairs'], default='coarse')
    ap.add_argument('--k-sigma', type=float, default=3.0)
    ap.add_argument('--gmm-c', type=float, default=3.0)
    ap.add_argument('--sigma0', type=float, default=0.0, help='GMM precision floor (px)')
    ap.add_argument('--no-xyz', action='store_true')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='')
    ap.add_argument('--reg-error', action='store_true', help='x/y/z error for known registration errors')
    ap.add_argument('--d-list', type=float, nargs='+', default=D_LIST_NM)
    ap.add_argument('--ndir', type=int, default=8)
    a = ap.parse_args(argv)

    presets = paper_presets()
    if a.list_presets:
        for i, (lab, c, mk, nk) in enumerate(presets):
            print(f'{i:2d}  {lab}')
        return
    cond, mol_key, noise_key = S.Condition(), 100, 100
    if a.preset is not None:
        _, cond, mol_key, noise_key = presets[a.preset]
    d = cond.to_dict()
    for arg, key in (('frames', 'frames'), ('molecules', 'molecules'), ('photons', 'photons'), ('m', 'm'),
                     ('background', 'background'), ('read_noise', 'read_noise'), ('camera', 'camera'),
                     ('psf', 'psf_sigma'), ('close_pairs', 'close_pair_fraction'), ('max_shift', 'max_shift_px'),
                     ('rot_sd', 'rot_sd_deg'), ('scale_sd', 'scale_sd')):
        v = getattr(a, arg)
        if v is not None:
            d[key] = v
    out = a.out or str(ROOT / 'results' / time.strftime('%Y%m%d_%H%M%S'))
    if a.reg_error:
        run_reg_error_sweep(d, a.d_list, a.reps, a.ndir, seed=20261218 if a.seed == PAPER_SEED else a.seed,
                            output=out)
        return
    s = RunSettings(condition=d, methods=[m.strip() for m in a.methods.split(',') if m.strip()], reps=a.reps,
                    seed=a.seed, mol_key=a.mol_key if a.mol_key is not None else mol_key,
                    noise_key=a.noise_key if a.noise_key is not None else noise_key, gmm_init=a.gmm_init,
                    k_sigma=a.k_sigma, gmm_c=a.gmm_c, gmm_sigma0_px=a.sigma0, xyz=not a.no_xyz,
                    device=a.device, output=out)
    run_benchmark(s)


if __name__ == '__main__':
    main()
