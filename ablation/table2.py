#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Table 2 of the manuscript (ablation of precision weighting and soft correspondence) from the
output of registration_benchmark.py:

  python ablation/registration_benchmark.py --out results/ablation --reps 60
  python ablation/table2.py results/ablation/sim_summary.csv

Rows: channel imbalance (S1, m = 0.9), high density (S2, 250 molecules/frame), 30 % missed +
50 % false detections (S3, fp = 0.5) and a short window (S4, 10 frames). Values: median TRE (nm).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROWS = [('S1', 0.9, 'Channel imbalance (m = 0.9)'), ('S2', 250, 'High density (250 /frame)'),
        ('S3', 0.5, '30% missed + 50% false detections'), ('S4', 10, 'Short window (10 frames)')]
COLS = [('pair', 'Classic pairing'), ('pair_ransac', 'Pairing + RANSAC'), ('pair_w', 'Weighted pairing'),
        ('gmm_eq', 'Equal-width GMM'), ('gmm', 'Precision-weighted GMM')]


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/ablation/sim_summary.csv')
    s = pd.read_csv(src)
    out = []
    for scen, x, label in ROWS:
        r = {'Scenario': label}
        for m, name in COLS:
            v = s[(s.scenario == scen) & (s.x == x) & (s.method == m)].median_tre_nm
            r[name] = round(float(v.iloc[0]), 2) if len(v) else None
        out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(src.with_name('table2.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 10):
        print(t.to_string(index=False))


if __name__ == '__main__':
    main()
