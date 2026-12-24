#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Statistics of Fig. 4 / Table 1: median [interquartile range] of the TRE and paired tests.

Within each condition the methods registered the same simulated images, so every moving FOV
gives one TRE per method. GMM is compared with each other method by the paired Wilcoxon
signed-rank test (two-sided) on these pairs (n = 40). The p values of one comparison
(e.g. classic pairing vs GMM) are Holm-corrected over the conditions in the input file
(13 conditions in the manuscript).

  python paper/stats_table1.py [paper/data/table1_tre.csv] [--out paper/output]

Writes table1.csv (the table of the manuscript) and tests.csv (all comparisons).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
METHODS = ['network', 'network200', 'pairs', 'gmm']
NAMES = {'network': 'DL, 1 frame', 'network200': 'DL, 200 frames', 'pairs': 'Classic pairing', 'gmm': 'GMM'}
COMPARISONS = [('pairs', 'gmm'), ('network200', 'gmm'), ('network', 'gmm')]
LABEL = {'D': {2: '2–5 molecules/frame', 5: '5–10 molecules/frame', 10: '10–20 molecules/frame',
               20: '20–40 molecules/frame', 40: '40–80 molecules/frame'},
         'P': {300: '300–600 photons', 500: '500–1000 photons', 800: '800–1500 photons',
               1500: '1500–3000 photons', 3000: '3000–6000 photons'},
         'M': {0.5: 'm = 0.5', 0.7: 'm = 0.7', 0.9: 'm = 0.9'}}


def holm(p):
    """Holm step-down adjusted p values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    k = len(p)
    adj = np.empty(k)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (k - rank) * p[i]))
        adj[i] = running
    return adj


def paired_tests(df):
    rows = []
    for (series, x), d in df.groupby(['series', 'x'], sort=False):
        w = d.pivot_table(index=['rep', 'fov'], columns='method', values='tre_nm')
        for a, b in COMPARISONS:
            if a not in w or b not in w:
                continue
            v = w[[a, b]].dropna()
            p = float(wilcoxon(v[a], v[b]).pvalue) if np.any(v[a] != v[b]) else 1.0
            rows.append(dict(series=series, x=x, comparison=f'{a} vs {b}', n=len(v),
                             median_a_nm=float(v[a].median()), median_b_nm=float(v[b].median()),
                             frac_b_better=float(np.mean(v[b] < v[a])), p_wilcoxon=p))
    t = pd.DataFrame(rows)
    t['p_holm'] = t.groupby('comparison')['p_wilcoxon'].transform(holm)
    return t


def fmt_p(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f'{p / 10 ** e:.1f}×10^{e}'
    return f'{p:.2g}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default=str(HERE / 'data' / 'table1_tre.csv'))
    ap.add_argument('--out', default=str(HERE / 'output'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv)
    tests = paired_tests(df)
    tests.to_csv(out / 'tests.csv', index=False)
    rows = []
    for (series, x), d in df.groupby(['series', 'x'], sort=False):
        r = {'Condition': LABEL.get(series, {}).get(x, f'{series} {x:g}')}
        for m in METHODS:
            v = d.loc[d.method == m, 'tre_nm']
            if len(v):
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                r[NAMES[m]] = f'{med:.2f} [{q1:.2f}, {q3:.2f}]'
        t = tests[(tests.series == series) & (tests.x == x) & (tests.comparison == 'pairs vs gmm')]
        if len(t):
            r['GMM vs pairing, p (Holm)'] = fmt_p(float(t.p_holm.iloc[0]))
        rows.append(r)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'table1.csv', index=False, encoding='utf-8-sig')
    with pd.option_context('display.width', 200, 'display.max_columns', 10):
        print(table.to_string(index=False))
        print('\nlargest Holm-corrected p, networks vs GMM:',
              tests[tests.comparison != 'pairs vs gmm'].groupby('comparison').p_holm.max().to_dict())
    print(f'\n-> {out / "table1.csv"}, {out / "tests.csv"}')


if __name__ == '__main__':
    main()
