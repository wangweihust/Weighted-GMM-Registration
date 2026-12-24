# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Simulation benchmark: registration error (TRE) and x/y/z localization error of the methods.

Methods
  pairs       classic pairing  (coarse registration -> RANSAC -> pairing least squares)
  gmm         precision-weighted GMM, started from the coarse registration (default) or
              from the classic pairing result (gmm_init='pairs')
  network     single-frame deep-learning network (median over frames)
  network200  200-frame joint deep-learning network

Per repetition: true transforms and images are simulated, every selected method estimates
FOV1->FOV2 and FOV3->FOV2, the TRE of each is computed, and (optionally) the x, y, z errors
of isolated molecules after registration with each method and with the true transforms.
"""
from __future__ import annotations

import csv
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from . import simulation as S
from .coarse import coarse_registration
from .evaluation import XYZEvaluator, rms
from .gmm import gmm_register
from .localization import localize_stack
from .pairing import classic_pairing

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / 'weights'
METHOD_LABELS = {'pairs': '经典配对', 'gmm': '精度加权GMM', 'network': '单帧网络', 'network200': '200帧网络',
                 'truth': '真值变换'}
METHOD_ORDER = ['network', 'network200', 'pairs', 'gmm']
FAIL_NM = 0.5 * S.PIX_NM            # failure: TRE > 0.5 px


class Cancelled(RuntimeError):
    pass


@dataclass
class RunSettings:
    condition: dict = field(default_factory=lambda: S.Condition().to_dict())
    methods: list = field(default_factory=lambda: ['pairs', 'gmm', 'network', 'network200'])
    reps: int = 20
    seed: int = 20261211
    mol_key: int = 2                 # paper: condition index (2 = medium condition)
    noise_key: int = 2
    gmm_init: str = 'coarse'         # 'coarse' or 'pairs'
    k_sigma: float = 3.0             # detection threshold (median + k MAD)
    gmm_c: float = 3.0               # kernel factor c
    gmm_sigma0_px: float = 0.0       # precision floor sigma0 (px)
    coarse_rot_deg: float = 3.0      # global similarity search range
    coarse_scale: tuple = (0.97, 1.03)
    xyz: bool = True
    device: str = 'cuda'
    output: str = ''
    name: str = ''

    def to_dict(self):
        d = asdict(self); d['coarse_scale'] = list(self.coarse_scale)
        return d


def _sync(device):
    try:
        import torch
        if str(device).startswith('cuda') and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


class Registrar:
    """Holds the networks (loaded once) and runs the selected methods on one simulated stack."""

    def __init__(self, s: RunSettings, log=print):
        import torch
        import cv2
        self.cv2 = cv2
        dev = s.device
        if str(dev).startswith('cuda') and not torch.cuda.is_available():
            log('CUDA 不可用，改用 CPU / CUDA not available, using the CPU')
            dev = 'cpu'
        self.device = dev
        self.s = s
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        nets = [m for m in s.methods if m in ('network', 'network200')]
        self.net = None
        if nets:
            from .network.inference import NetworkRegistration
            self.net = NetworkRegistration(WEIGHTS, dev, which=nets)

    def run(self, stacks):
        """Returns {method: ({0: A1, 2: A3}, seconds)} and the localization counts."""
        s, F = self.s, stacks.shape[1]
        out, info = {}, {}
        for m in ('network', 'network200'):
            if m in s.methods:
                t0 = time.perf_counter()
                est = self.net.estimate(m, stacks)
                out[m] = (est, time.perf_counter() - t0)
        if 'pairs' in s.methods or 'gmm' in s.methods:
            t0 = time.perf_counter()
            clouds = {k: localize_stack(stacks[k], self.device, k_sigma=s.k_sigma, chunk=min(32, F)) for k in range(3)}
            _sync(self.device)
            t_loc = time.perf_counter() - t0
            info = {k: len(clouds[k]['x']) for k in range(3)}
            est_p, est_g, t_c, t_p, t_g = {}, {}, 0.0, 0.0, 0.0
            for k in S.MOVING:
                ref, mov = clouds[S.REF], clouds[k]
                t0 = time.perf_counter()
                A_t, A_g = coarse_registration(ref, mov, F, S.SIZE, s.coarse_rot_deg, *s.coarse_scale)
                t_c += time.perf_counter() - t0
                need_pairs = 'pairs' in s.methods or s.gmm_init == 'pairs'
                if need_pairs:
                    t0 = time.perf_counter()
                    est_p[k], _ = classic_pairing(ref, mov, F, A_t, A_g, self.cv2)
                    t_p += time.perf_counter() - t0
                if 'gmm' in s.methods:
                    A0 = est_p[k] if s.gmm_init == 'pairs' else A_g
                    t0 = time.perf_counter()
                    est_g[k], _ = gmm_register(ref, mov, 0, F, np.asarray(A0, np.float64).copy(), S.SIZE,
                                               same_frame=True, device=self.device, c_eff=s.gmm_c,
                                               sigma0=s.gmm_sigma0_px)
                    _sync(self.device)
                    t_g += time.perf_counter() - t0
            if 'pairs' in s.methods:
                out['pairs'] = (est_p, t_loc + t_c + t_p)
            if 'gmm' in s.methods:
                out['gmm'] = (est_g, t_loc + t_c + t_g + (t_p if s.gmm_init == 'pairs' else 0.0))
        return out, info


TRIAL_FIELDS = ['rep', 'fov', 'method', 'tre_nm', 'failed', 'seconds', 'n_locs_ref', 'n_locs_mov',
                'n_xy', 'x_rmse_nm', 'y_rmse_nm', 'dx_reg_rmse_nm', 'dy_reg_rmse_nm',
                'n_z', 'z_rmse_nm', 'dz_reg_rmse_nm']


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); out[i] = min(1.0, run)
    return out


def run_benchmark(s: RunSettings, log=print, progress=lambda f: None, cancel: threading.Event | None = None,
                  registrar: Registrar | None = None):
    """Runs s.reps repetitions. Writes trials.csv, summary.csv, xyz_summary.csv, stats.csv,
    settings.json and tre_xyz.png into s.output. Returns a dict with the summaries."""
    cond = S.Condition.from_dict(s.condition)
    out = Path(s.output); out.mkdir(parents=True, exist_ok=True)
    (out / 'settings.json').write_text(json.dumps(s.to_dict(), indent=2, ensure_ascii=False), encoding='utf-8')
    methods = [m for m in METHOD_ORDER if m in s.methods]
    if 'network200' in methods and cond.frames != 200:
        log(f'注意：200帧网络按 200 帧训练，当前帧数 {cond.frames} / note: the 200-frame network was trained with 200 frames')
    reg = registrar or Registrar(s, log)
    log(f'设备 / device: {reg.device}')
    fh = (out / 'trials.csv').open('w', newline='', encoding='utf-8')
    wr = csv.DictWriter(fh, fieldnames=TRIAL_FIELDS); wr.writeheader()
    tre = {m: [] for m in methods}
    secs = {m: [] for m in methods}
    pool = {m: dict(ex=[], ey=[], gx=[], gy=[], ez=[], dz=[]) for m in methods + ['truth']}
    t_start = time.time()
    try:
        for r in range(s.reps):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            rng_mol = np.random.default_rng([s.seed, s.mol_key, r])
            A_true = S.true_transforms(rng_mol, cond)
            rng_noise = np.random.default_rng([s.seed, s.noise_key, r, 1])
            stacks, mols = S.simulate(rng_mol, rng_noise, A_true, cond)
            res, nl = reg.run(stacks)
            ev = XYZEvaluator(stacks, mols, A_true) if s.xyz else None
            rows = []
            if ev is not None:
                e = ev.errors(A_true)
                for key in pool['truth']:
                    pool['truth'][key].append(e[key])
                for k in S.MOVING:
                    rows.append(dict(rep=r, fov=k + 1, method='truth', tre_nm=0.0, failed=0, seconds=0.0,
                                     n_xy=len(e['ex']), x_rmse_nm=rms(e['ex']), y_rmse_nm=rms(e['ey']),
                                     dx_reg_rmse_nm=0.0, dy_reg_rmse_nm=0.0, n_z=len(e['ez']),
                                     z_rmse_nm=rms(e['ez']), dz_reg_rmse_nm=0.0))
            for m in methods:
                est, sec = res[m]
                secs[m].append(sec)
                e = ev.errors(est) if ev is not None else None
                if e is not None:
                    for key in pool[m]:
                        pool[m][key].append(e[key])
                for k in S.MOVING:
                    t = S.tre_nm(est[k], A_true[k])
                    tre[m].append(t)
                    row = dict(rep=r, fov=k + 1, method=m, tre_nm=t, failed=int(t > FAIL_NM), seconds=sec,
                               n_locs_ref=nl.get(S.REF, '') if m in ('pairs', 'gmm') else '',
                               n_locs_mov=nl.get(k, '') if m in ('pairs', 'gmm') else '')
                    if e is not None:
                        row.update(n_xy=len(e['ex']), x_rmse_nm=rms(e['ex']), y_rmse_nm=rms(e['ey']),
                                   dx_reg_rmse_nm=rms(e['gx']), dy_reg_rmse_nm=rms(e['gy']), n_z=len(e['ez']),
                                   z_rmse_nm=rms(e['ez']), dz_reg_rmse_nm=rms(e['dz']))
                    rows.append(row)
            wr.writerows(rows); fh.flush()
            msg = ', '.join(f'{METHOD_LABELS[m]} {np.mean(tre[m][-2:]):.2f}' for m in methods)
            log(f'重复 {r + 1}/{s.reps}：TRE（两个视场平均）{msg} nm  [{time.time() - t_start:.0f} s]')
            progress((r + 1) / s.reps)
    finally:
        fh.close()
    return summarize(s, methods, tre, secs, pool, out, log)


def summarize(s, methods, tre, secs, pool, out, log=print):
    # ---- TRE summary
    summ = []
    for m in methods:
        t = np.array(tre[m])
        q1, med, q3 = np.percentile(t, [25, 50, 75])
        summ.append(dict(method=m, label=METHOD_LABELS[m], n=len(t), median_nm=med, q1_nm=q1, q3_nm=q3,
                         mean_nm=float(t.mean()), rmse_nm=rms(t), failures=int((t > FAIL_NM).sum()),
                         median_seconds=float(np.median(secs[m]))))
    _write(out / 'summary.csv', summ)
    # ---- xyz summary (pooled over all isolated molecules and repetitions)
    xyz = []
    if s.xyz:
        for m in ['truth'] + methods:
            P = {k: np.concatenate(v) if v else np.zeros(0) for k, v in pool[m].items()}
            xyz.append(dict(method=m, label=METHOD_LABELS[m], n_xy=len(P['ex']), x_rmse_nm=rms(P['ex']),
                            y_rmse_nm=rms(P['ey']), dx_reg_rmse_nm=rms(P['gx']), dy_reg_rmse_nm=rms(P['gy']),
                            n_z=len(P['ez']), z_rmse_nm=rms(P['ez']), dz_reg_rmse_nm=rms(P['dz']),
                            x_median_abs_nm=float(np.median(np.abs(P['ex']))) if len(P['ex']) else float('nan'),
                            y_median_abs_nm=float(np.median(np.abs(P['ey']))) if len(P['ey']) else float('nan'),
                            z_median_abs_nm=float(np.median(np.abs(P['ez']))) if len(P['ez']) else float('nan')))
        _write(out / 'xyz_summary.csv', xyz)
    # ---- paired Wilcoxon signed-rank tests on TRE, Holm-corrected over the comparisons of this run
    stats = []
    if len(methods) > 1 and len(tre[methods[0]]) >= 6:
        from scipy.stats import wilcoxon
        pairs = [(a, b) for i, a in enumerate(methods) for b in methods[i + 1:]]
        raw = []
        for a, b in pairs:
            x, y = np.array(tre[a]), np.array(tre[b])
            raw.append(float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0)
        adj = holm(raw)
        for (a, b), p, q in zip(pairs, raw, adj):
            stats.append(dict(method_a=a, method_b=b, median_a_nm=float(np.median(tre[a])),
                              median_b_nm=float(np.median(tre[b])),
                              median_ratio_a_over_b=float(np.median(tre[a]) / np.median(tre[b])),
                              p_wilcoxon=p, p_holm=float(q)))
        _write(out / 'stats.csv', stats)
    # ---- log
    log('\n配准误差 TRE（nm）/ registration error')
    log(f'{"方法":10s} {"n":>4s} {"中位数":>8s} {"四分位区间":>16s} {"失败":>5s} {"耗时 s":>7s}')
    for r in summ:
        log(f'{r["label"]:10s} {r["n"]:4d} {r["median_nm"]:8.2f} {r["q1_nm"]:7.2f}-{r["q3_nm"]:<7.2f} '
            f'{r["failures"]:5d} {r["median_seconds"]:7.2f}')
    if xyz:
        log('\n孤立分子 x/y/z 误差（RMS，nm；dx/dy/dz 为配准引起的部分）')
        for r in xyz:
            log(f'{r["label"]:10s} x {r["x_rmse_nm"]:6.2f}  y {r["y_rmse_nm"]:6.2f}  z {r["z_rmse_nm"]:6.2f} | '
                f'dx {r["dx_reg_rmse_nm"]:6.2f}  dy {r["dy_reg_rmse_nm"]:6.2f}  dz {r["dz_reg_rmse_nm"]:6.2f}  '
                f'(n = {r["n_xy"]})')
    if stats:
        log('\n配对 Wilcoxon 检验（Holm 校正）')
        for r in stats:
            log(f'{METHOD_LABELS[r["method_a"]]} vs {METHOD_LABELS[r["method_b"]]}: '
                f'比值 {r["median_ratio_a_over_b"]:.2f}, p = {r["p_holm"]:.2g}')
    try:
        plot_benchmark(out / 'tre_xyz.png', methods, tre, xyz)
    except Exception as e:  # noqa: BLE001
        log(f'作图失败 / plotting failed: {e}')
    log(f'\n结果已保存 / saved to: {out}')
    return dict(summary=summ, xyz=xyz, stats=stats, tre=tre, output=str(out))


def _write(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


COLORS = {'network': '#9e9e9e', 'network200': '#616161', 'pairs': '#4c72b0', 'gmm': '#c44e52', 'truth': '#000000'}


def plot_benchmark(path, methods, tre, xyz, fig=None):
    """Left: TRE of every repetition and FOV (bar = median). Right: x/y/z error caused by the
    registration (RMS over isolated molecules, relative to the true transforms)."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, LogLocator
    if fig is None:
        fig = Figure(figsize=(7.2, 3.0))
    fig.clear()
    ax1 = fig.add_subplot(1, 2, 1)
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods):
        t = np.array(tre[m])
        ax1.scatter(i + rng.uniform(-0.15, 0.15, len(t)), t, s=8, color=COLORS[m], alpha=0.55, lw=0)
        ax1.plot([i - 0.28, i + 0.28], [np.median(t)] * 2, color='k', lw=1.6)
    ax1.set_yscale('log')
    ax1.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax1.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
    ax1.axhline(FAIL_NM, color='0.6', lw=0.8, ls='--')
    ax1.text(len(methods) - 0.5, FAIL_NM * 0.85, 'failure (0.5 px)', ha='right', va='top', fontsize=7, color='0.4')
    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels([_en(m) for m in methods])
    ax1.set_ylabel('TRE (nm)')
    ax1.set_title('Registration error (bar = median)', loc='left', fontsize=9)
    ax2 = fig.add_subplot(1, 2, 2)
    rows = [r for r in xyz if r['method'] != 'truth']
    if rows:
        x = np.arange(len(rows)); w = 0.26
        for j, (key, name, col) in enumerate((('dx_reg_rmse_nm', 'x', '#4c72b0'), ('dy_reg_rmse_nm', 'y', '#55a868'),
                                              ('dz_reg_rmse_nm', 'z', '#c44e52'))):
            ax2.bar(x + (j - 1) * w, [r[key] for r in rows], w, label=name, color=col)
        ax2.set_xticks(x); ax2.set_xticklabels([_en(r['method']) for r in rows])
        ax2.set_ylabel('Added error (RMS, nm)')
        ax2.legend(frameon=False, fontsize=8, ncol=3, loc='upper left', bbox_to_anchor=(0, 1.0))
        ax2.set_ylim(0, max(max(r[k] for r in rows) for k in ('dx_reg_rmse_nm', 'dy_reg_rmse_nm', 'dz_reg_rmse_nm')) * 1.25)
        ax2.set_title('x, y, z error caused by registration', loc='left', fontsize=9)
    else:
        ax2.axis('off')
    for ax in (ax1, ax2):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200)


def _en(m):
    return {'network': 'Net\n1 frame', 'network200': 'Net\n200 frames', 'pairs': 'Classic\npairing',
            'gmm': 'GMM', 'truth': 'True\ntransform'}[m]


# ====================================================================== known registration error
D_LIST_NM = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]


def run_reg_error_sweep(cond_dict, d_list=D_LIST_NM, reps=20, ndir=8, seed=20261218, output='',
                        log=print, progress=lambda f: None, cancel=None):
    """x, y, z error of isolated molecules when the true transforms of FOV1 and FOV3 are offset
    by a translation of known length d (random direction, independently for each FOV), so that
    TRE = d. Writes reg_error_trials.csv, reg_error_summary.csv and reg_error_xyz.png."""
    cond = S.Condition.from_dict(cond_dict)
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    (out / 'settings.json').write_text(json.dumps(dict(condition=cond.to_dict(), d_list=list(d_list), reps=reps,
                                                       ndir=ndir, seed=seed), indent=2), encoding='utf-8')
    pool = {d: dict(ex=[], ey=[], ez=[], dz=[], gx=[], gy=[]) for d in d_list}
    fields = ['rep', 'd_nm', 'dir', 'tre1_nm', 'tre3_nm', 'n_xy', 'x_rmse_nm', 'y_rmse_nm', 'dx_reg_rmse_nm',
              'dy_reg_rmse_nm', 'n_z', 'z_rmse_nm', 'dz_reg_rmse_nm']
    fh = (out / 'reg_error_trials.csv').open('w', newline='', encoding='utf-8')
    wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
    t0 = time.time()
    try:
        for r in range(reps):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            rng_mol = np.random.default_rng([seed, 7, r])
            A_true = S.true_transforms(rng_mol, cond)
            stacks, mols = S.simulate(rng_mol, np.random.default_rng([seed, 9, r]), A_true, cond)
            ev = XYZEvaluator(stacks, mols, A_true)
            rng_dir = np.random.default_rng([seed, 8, r])
            for d in d_list:
                nd = 1 if d == 0 else ndir
                for j in range(nd):
                    A = {1: A_true[1]}
                    for k in S.MOVING:
                        ang = rng_dir.uniform(0, 2 * np.pi)
                        Ak = A_true[k].copy()
                        Ak[:, 2] += d / S.PIX_NM * np.array([math.cos(ang), math.sin(ang)])
                        A[k] = Ak
                    e = ev.errors(A)
                    w = ndir if d == 0 else 1          # d = 0 is computed once; same weight as the others
                    for _ in range(w):
                        for key in pool[d]:
                            pool[d][key].append(e[key])
                    wr.writerow(dict(rep=r, d_nm=d, dir=j, tre1_nm=S.tre_nm(A[0], A_true[0]),
                                     tre3_nm=S.tre_nm(A[2], A_true[2]), n_xy=len(e['ex']), x_rmse_nm=rms(e['ex']),
                                     y_rmse_nm=rms(e['ey']), dx_reg_rmse_nm=rms(e['gx']), dy_reg_rmse_nm=rms(e['gy']),
                                     n_z=len(e['ez']), z_rmse_nm=rms(e['ez']), dz_reg_rmse_nm=rms(e['dz'])))
            fh.flush()
            log(f'重复 {r + 1}/{reps}：孤立分子 {len(ev.iso)} 个  [{time.time() - t0:.0f} s]')
            progress((r + 1) / reps)
    finally:
        fh.close()
    rows = []
    for d in d_list:
        P = {k: np.concatenate(v) for k, v in pool[d].items()}
        rows.append(dict(d_nm=d, n_xy=len(P['ex']) // ndir, x_rmse_nm=rms(P['ex']), y_rmse_nm=rms(P['ey']),
                         dx_reg_rmse_nm=rms(P['gx']), dy_reg_rmse_nm=rms(P['gy']), n_z=len(P['ez']) // ndir,
                         z_rmse_nm=rms(P['ez']), dz_reg_rmse_nm=rms(P['dz']),
                         x_median_abs_nm=float(np.median(np.abs(P['ex']))),
                         y_median_abs_nm=float(np.median(np.abs(P['ey']))),
                         z_median_abs_nm=float(np.median(np.abs(P['ez'])))))
    _write(out / 'reg_error_summary.csv', rows)
    log('\n d (nm) |  x RMS  y RMS  z RMS | 配准引起 dx    dy    dz  (nm)')
    for r in rows:
        log(f'{r["d_nm"]:7.1f} | {r["x_rmse_nm"]:6.2f} {r["y_rmse_nm"]:6.2f} {r["z_rmse_nm"]:6.2f} | '
            f'{r["dx_reg_rmse_nm"]:6.2f} {r["dy_reg_rmse_nm"]:6.2f} {r["dz_reg_rmse_nm"]:6.2f}')
    try:
        plot_reg_error(out / 'reg_error_xyz.png', rows)
    except Exception as e:  # noqa: BLE001
        log(f'作图失败 / plotting failed: {e}')
    log(f'\n结果已保存 / saved to: {out}')
    return dict(rows=rows, output=str(out))


def plot_reg_error(path, rows, fig=None):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter
    if fig is None:
        fig = Figure(figsize=(7.2, 3.0))
    fig.clear()
    d = np.array([r['d_nm'] for r in rows])
    pos = d > 0
    xs = np.where(pos, d, np.nan)
    a = fig.add_subplot(1, 2, 1); b = fig.add_subplot(1, 2, 2)
    for key, name, col in (('x', 'x', '#4c72b0'), ('y', 'y', '#55a868'), ('z', 'z', '#c44e52')):
        tot = np.array([r[f'{key}_rmse_nm'] for r in rows])
        add = np.array([r[f'd{key}_reg_rmse_nm'] for r in rows])
        a.plot(xs[pos], tot[pos], 'o-', ms=3, color=col, label=name)
        if not pos.all():
            a.axhline(tot[~pos][0], color=col, lw=0.6, ls=':')
        b.plot(xs[pos], add[pos], 'o-', ms=3, color=col, label=name)
    b.plot(xs[pos], xs[pos], color='0.6', lw=0.8, ls='--', label='y = d')
    for ax, t, yl in ((a, 'Total error (dotted: d = 0)', 'Localization error (RMS, nm)'),
                      (b, 'Error caused by registration', 'Added error (RMS, nm)')):
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_xlabel('Registration error d (TRE, nm)'); ax.set_ylabel(yl)
        ax.set_title(t, loc='left', fontsize=9); ax.legend(frameon=False, fontsize=8)
        ax.spines[['top', 'right']].set_visible(False); ax.tick_params(labelsize=8)
    b.set_yscale('log')
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200)
