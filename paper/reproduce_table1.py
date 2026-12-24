#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Re-runs the 13 simulated conditions of Fig. 4 / Table 1 of the manuscript with the original
seeds (20 repetitions x 2 moving FOVs = 40 TRE values per method and condition).

Outputs (in --out):
  rowNN/                 full output of every condition (trials.csv, summary.csv, ...)
  table1_tre.csv         one row per condition x repetition x FOV x method: series, x, rep, fov, method, tre_nm
                         (same format as paper/data/table1_tre.csv, so stats_table1.py and fig4.py can use it)
  comparison_with_paper.csv   median TRE of this run next to the value printed in Table 1

  python paper/reproduce_table1.py --out results/table1 [--device cuda] [--reps 20] [--methods pairs,gmm]

The two network methods need the weight files in weights/ (see weights/README.md).
With the same software versions on a CUDA GPU the medians are reproduced exactly; on another
GPU/CPU or with other library versions small differences can occur.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from silmreg.benchmark import RunSettings, run_benchmark, Registrar  # noqa: E402
from silmreg.presets import paper_presets, PAPER_SEED  # noqa: E402

# preset index -> (series, x) used in Fig. 4 / Table 1
ROWS = {0: ('D', 2), 1: ('D', 5), 2: ('D', 10), 3: ('D', 20), 4: ('D', 40),
        5: ('P', 300), 6: ('P', 500), 7: ('P', 800), 8: ('P', 1500), 9: ('P', 3000),
        10: ('M', 0.5), 11: ('M', 0.7), 12: ('M', 0.9)}

# Median TRE (nm) printed in Table 1 of the manuscript (n = 40 per cell)
REFERENCE = {
    0: dict(network=16.23, network200=11.10, pairs=3.81, gmm=2.75),
    1: dict(network=7.94, network200=10.02, pairs=2.66, gmm=2.15),
    2: dict(network=6.67, network200=6.99, pairs=2.13, gmm=1.62),
    3: dict(network=5.61, network200=5.25, pairs=1.67, gmm=1.48),
    4: dict(network=5.68, network200=6.26, pairs=1.23, gmm=1.17),
    5: dict(network=11.30, network200=10.09, pairs=4.80, gmm=4.12),
    6: dict(network=8.13, network200=7.24, pairs=2.88, gmm=2.41),
    7: dict(network=5.36, network200=6.05, pairs=2.01, gmm=1.40),
    8: dict(network=6.47, network200=8.64, pairs=1.16, gmm=0.89),
    9: dict(network=4.43, network200=10.30, pairs=0.78, gmm=0.48),
    10: dict(network=5.76, network200=11.43, pairs=1.44, gmm=1.26),
    11: dict(network=5.66, network200=10.24, pairs=1.70, gmm=1.38),
    12: dict(network=7.29, network200=6.34, pairs=1.73, gmm=1.52),
}


def main():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8', errors='replace')
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ROOT / 'results' / ('table1_' + time.strftime('%Y%m%d_%H%M%S'))))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--rows', default=','.join(map(str, ROWS)), help='preset indices, e.g. 0,1,2')
    ap.add_argument('--methods', default='network,network200,pairs,gmm')
    ap.add_argument('--no-xyz', action='store_true', help='skip the x/y/z error of isolated molecules (faster)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    presets = paper_presets()
    rows = [int(x) for x in a.rows.split(',')]
    methods = [m.strip() for m in a.methods.split(',') if m.strip()]
    reg, table, tre_rows = None, [], []
    for si in rows:
        lab, cond, mk, nk = presets[si]
        series, xval = ROWS[si]
        print(f'\n===== {lab} =====', flush=True)
        s = RunSettings(condition=cond.to_dict(), methods=methods, reps=a.reps, seed=PAPER_SEED, mol_key=mk,
                        noise_key=nk, xyz=not a.no_xyz, device=a.device, output=str(out / f'row{si:02d}'), name=lab)
        reg = reg or Registrar(s)
        reg.s = s
        res = run_benchmark(s, registrar=reg)
        with (out / f'row{si:02d}' / 'trials.csv').open(encoding='utf-8') as fh:
            for t in csv.DictReader(fh):
                if t['method'] in methods:
                    tre_rows.append(dict(series=series, x=xval, rep=int(t['rep']), fov=int(t['fov']),
                                         method=t['method'], tre_nm=float(t['tre_nm'])))
        for r in res['summary']:
            ref = REFERENCE.get(si, {}).get(r['method'], float('nan'))
            table.append(dict(condition=lab, method=r['method'], median_nm=round(r['median_nm'], 3),
                              paper_median_nm=ref, difference_nm=round(r['median_nm'] - ref, 3),
                              failures=r['failures']))
    for name, data in (('table1_tre.csv', tre_rows), ('comparison_with_paper.csv', table)):
        with (out / name).open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    print('\n条件 / condition | 方法 / method | 本次 / this run | 论文 / paper | 差 / diff (nm)')
    for t in table:
        print(f'{t["condition"]:28s} {t["method"]:11s} {t["median_nm"]:7.2f} {t["paper_median_nm"]:7.2f} '
              f'{t["difference_nm"]:+7.3f}')
    d = np.array([abs(t['difference_nm']) for t in table if np.isfinite(t['difference_nm'])])
    if a.reps == 20 and len(d):
        print(f'\n最大差值 / largest difference: {d.max():.3f} nm')
    print(f'\nNext: python paper/stats_table1.py {out / "table1_tre.csv"}', flush=True)


if __name__ == '__main__':
    main()
