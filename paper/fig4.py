#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Fig. 4 of the manuscript: TRE of the four methods vs molecule density (a), photons per
molecule (b) and modulation depth (c). Dots: one moving FOV each (n = 40); black bar: median;
brackets: GMM vs each other method, paired Wilcoxon signed-rank test, Holm-corrected
(* p < 0.05, ** p < 0.01, *** p < 0.001, n.s. not significant).

  python paper/stats_table1.py                       # writes paper/output/tests.csv
  python paper/fig4.py [paper/data/table1_tre.csv] [--tests paper/output/tests.csv] [--out paper/output]

Writes Fig4_TRE.png and Fig4_TRE.pdf; with --ai also an Illustrator-editable .ai file
(see arialize.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

HERE = Path(__file__).resolve().parent
METHODS = ['network', 'network200', 'pairs', 'gmm']
LABEL = {'network': 'DL, 1 frame', 'network200': 'DL, 200 frames', 'pairs': 'Classic pairing, 3σ', 'gmm': 'GMM, 3σ'}
COLOR = {'network': '#CC79A7', 'network200': '#009E73', 'pairs': '#E69F00', 'gmm': '#0072B2'}
COMP = [('pairs', 'pairs vs gmm'), ('network200', 'network200 vs gmm'), ('network', 'network vs gmm')]
TITLE = {'D': 'Registration error vs molecule density', 'P': 'Registration error vs photons per molecule',
         'M': 'Registration error vs modulation depth m'}
DENS_HI = {2: 5, 5: 10, 10: 20, 20: 40, 40: 80}
PHOT_HI = {300: 600, 500: 1000, 800: 1500, 1500: 3000, 3000: 6000}


def panel_label(series, x):
    if series == 'D':
        return f'{x:g}–{DENS_HI.get(x, 2 * x):g} /frame'
    if series == 'P':
        return f'{x:g}–{PHOT_HI.get(x, 2 * x):g} ph'
    return f'm = {x:g}'


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in names), 'sans-serif')
    plt.rcParams.update({
        'font.family': family, 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 8, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
        'savefig.dpi': 400, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False})


def log_axis(ax, lo, hi):
    ax.set_yscale('log')
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,) if hi / lo > 300 else (1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def strip(ax, d, methods, seed):
    rng = np.random.default_rng(seed)
    for i, m in enumerate(methods):
        v = d.loc[d.method == m, 'tre_nm'].dropna().values
        v = v[v > 0]
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=7, color=COLOR[m], alpha=0.55, lw=0, zorder=2)
        med = float(np.median(v))
        ax.plot([i - 0.3, i + 0.3], [med] * 2, color='k', lw=1.6, zorder=3, solid_capstyle='butt')
        txt = f'{med:.2f}' if med < 10 else (f'{med:.1f}' if med < 100 else f'{med:.0f}')
        top = float(v[v <= med * 20].max())
        ax.annotate(txt, (i, top), xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([LABEL[m] for m in methods], rotation=45, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.6, len(methods) - 0.4)


def series_figure(df, tests, series, letter, footnote=False):
    d = df[df.series == series]
    methods = [m for m in METHODS if (d.method == m).any()]
    xs = sorted(d.x.unique())
    H = 3.3 + (0.3 if footnote else 0.0)
    fig, axs = plt.subplots(1, len(xs), figsize=(7.2, H), sharey=True, squeeze=False)
    v = d.tre_nm[d.tre_nm > 0]
    lo, hi = v.min() / 1.5, v.max() * 3.0
    gi = methods.index('gmm')
    for j, xv in enumerate(xs):
        ax = axs[0, j]
        strip(ax, d[d.x == xv], methods, seed=j)
        log_axis(ax, lo, hi)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for lvl, (m, comp) in enumerate(COMP):
            row = tests[(tests.series == series) & np.isclose(tests.x, xv) & (tests.comparison == comp)]
            if m not in methods or not len(row):
                continue
            s = stars(float(row.p_holm.iloc[0]))
            i0 = methods.index(m)
            y = 1.03 + 0.105 * lvl
            ax.plot([i0, i0, gi, gi], [y - 0.025, y, y, y - 0.025], transform=tr, color='0.25', lw=0.7,
                    clip_on=False)
            ax.text((i0 + gi) / 2, y + (0.012 if s == 'n.s.' else 0.0), s, transform=tr, ha='center',
                    va='bottom', fontsize=6 if s == 'n.s.' else 7, color='0.45' if s == 'n.s.' else '0.15',
                    clip_on=False)
        ax.set_title(panel_label(series, xv), fontsize=8, pad=36)
        if j:
            ax.tick_params(axis='y', labelleft=False)
        else:
            ax.set_ylabel('Registration error, TRE (nm)')
    bottom = 0.3 / H if footnote else 0.0
    fig.tight_layout(w_pad=0.6, rect=(0.03, bottom, 1, 1 - 0.3 / H))
    fig.text(0.0, 1 - 0.02 / H, letter, ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(0.05, 1 - 0.04 / H, TITLE[series], ha='left', va='top', fontsize=9)
    if footnote:
        fig.text(0.03, 0.04 / H, 'Brackets: GMM vs each method, paired Wilcoxon signed-rank test (n = 40), '
                 'Holm-corrected; * p < 0.05, ** p < 0.01, *** p < 0.001, n.s. not significant.',
                 fontsize=7, color='0.3', ha='left', va='bottom')
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default=str(HERE / 'data' / 'table1_tre.csv'))
    ap.add_argument('--tests', default=str(HERE / 'output' / 'tests.csv'))
    ap.add_argument('--out', default=str(HERE / 'output'))
    ap.add_argument('--ai', action='store_true', help='also write an Illustrator-editable .ai (needs pypdf)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv)
    tests = pd.read_csv(a.tests)
    style()
    parts = []
    for k, series in enumerate(('D', 'P', 'M')):
        fig = series_figure(df, tests, series, 'abc'[k], footnote=(series == 'M'))
        p = out / f'Fig4{"abc"[k]}.pdf'
        fig.savefig(p, bbox_inches=None)
        fig.savefig(p.with_suffix('.png'), bbox_inches=None)
        plt.close(fig)
        parts.append(p)
    # stack the three rows into one figure
    from PIL import Image
    ims = [Image.open(p.with_suffix('.png')).convert('RGB') for p in parts]
    W = max(i.width for i in ims)
    full = Image.new('RGB', (W, sum(i.height for i in ims)), 'white')
    y = 0
    for i in ims:
        full.paste(i, (0, y))
        y += i.height
    full.save(out / 'Fig4_TRE.png', dpi=(400, 400))
    try:
        from pypdf import PdfReader, PdfWriter, Transformation
        pages = [PdfReader(str(p)).pages[0] for p in parts]
        hs = [float(pg.mediabox.height) for pg in pages]
        w = max(float(pg.mediabox.width) for pg in pages)
        wr = PdfWriter()
        base = wr.add_blank_page(width=w, height=sum(hs))
        y = sum(hs)
        for pg, h in zip(pages, hs):
            y -= h
            base.merge_transformed_page(pg, Transformation().translate(0, y))
        wr.write(str(out / 'Fig4_TRE.pdf'))
    except ImportError:
        print('pypdf not installed: the three rows are in Fig4a/b/c.pdf')
    if a.ai:
        import sys
        sys.path.insert(0, str(HERE))
        from arialize import arialize
        arialize(str(out / 'Fig4_TRE.pdf'), str(out / 'Fig4_TRE_arial.ai'))
    print('->', out / 'Fig4_TRE.png')


if __name__ == '__main__':
    main()
