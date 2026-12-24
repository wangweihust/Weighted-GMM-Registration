#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Fig. 5 of the manuscript: precision and accuracy of x, y, z of one molecule vs its height z for
registration errors TRE = 1, 10, 20, 50 and 100 nm (merge-first SiLM processing, 1000 photons,
background 10 photons/px, m = 0.9, 20000 noise realizations per z, z step 5 nm).

The data are made by
  python tools/reg_error_vs_z_merged.py --device cuda --photons 1000 --background 10 --read-noise 1.5 ^
         --m 0.9 --z 0 250 5 --d-list 1 10 20 50 100 --n 20000 --ndir 8 --out results/fig5
(about 2 h on an RTX 4090); paper/data/fig5_reg_error_vs_z.csv is the output used in the manuscript.

  python paper/fig5.py [paper/data/fig5_reg_error_vs_z.csv] [--out paper/output] [--ai]

Accuracy is drawn on a log axis from 0.01 nm; smaller values are drawn on the bottom edge.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
FLOOR = 0.01


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default=str(HERE / 'data' / 'fig5_reg_error_vs_z.csv'))
    ap.add_argument('--out', default=str(HERE / 'output'))
    ap.add_argument('--ai', action='store_true', help='also write an Illustrator-editable .ai (needs pypdf)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in names), 'sans-serif')
    plt.rcParams.update({
        'font.family': family, 'pdf.fonttype': 42, 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
        'legend.fontsize': 8, 'legend.title_fontsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left', 'savefig.dpi': 400,
        'axes.unicode_minus': False})
    d = pd.read_csv(a.csv)
    ds = sorted(d.d_nm.unique())
    cmap = plt.get_cmap('viridis')
    colr = {dv: cmap(0.12 + 0.78 * i / max(len(ds) - 1, 1)) for i, dv in enumerate(ds)}
    colr[ds[0]] = 'black'
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True)
    for j, c in enumerate('xyz'):
        for dv in ds:
            s = d[d.d_nm == dv].sort_values('z_nm')
            lw, ls = (1.6, '--') if dv == ds[0] else (1.2, '-')
            axs[0, j].plot(s.z_nm, s[f'precision_{c}_nm'], color=colr[dv], lw=lw, ls=ls)
            axs[1, j].plot(s.z_nm, np.maximum(s[f'accuracy_{c}_nm'], FLOOR), color=colr[dv], lw=lw, ls=ls)
        axs[0, j].set_title(f'{c}: precision')
        axs[1, j].set_title(f'{c}: accuracy')
        axs[1, j].set_yscale('log')
        axs[1, j].set_ylim(FLOOR, 100)
        axs[1, j].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        axs[1, j].set_xlabel('z (nm)')
        axs[1, j].xaxis.set_major_locator(MultipleLocator(50))
        axs[1, j].set_xlim(0, 250)
    axs[0, 0].set_ylim(9, 11)
    axs[0, 1].set_ylim(9, 11)
    axs[0, 2].set_ylim(2.5, 5)
    axs[0, 0].set_ylabel('Precision: s.d. (nm)')
    axs[1, 0].set_ylabel('Accuracy (nm)')
    for ax, letter in ((axs[0, 0], 'a'), (axs[1, 0], 'b')):
        ax.text(-0.26, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')
    handles = [Line2D([], [], color=colr[dv], lw=1.6 if dv == ds[0] else 1.3, ls='--' if dv == ds[0] else '-')
               for dv in ds]
    fig.legend(handles, [f'{dv:g} nm' for dv in ds], loc='upper center', ncol=len(ds), frameon=False,
               title='Registration error (TRE)', bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=0.8)
    fig.savefig(out / 'Fig5_reg_error_vs_z.png')
    fig.savefig(out / 'Fig5_reg_error_vs_z.pdf')
    plt.close(fig)
    if a.ai:
        sys.path.insert(0, str(HERE))
        from arialize import arialize
        arialize(str(out / 'Fig5_reg_error_vs_z.pdf'), str(out / 'Fig5_reg_error_vs_z_arial.ai'))
    print('->', out / 'Fig5_reg_error_vs_z.png')


if __name__ == '__main__':
    main()
