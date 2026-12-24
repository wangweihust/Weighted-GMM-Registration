#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
图形界面：调制型 SMLM（SiLM）多视场配准方法的仿真对比
GUI for the simulation comparison of multi-FOV registration methods for SiLM data.

Tab 1 方法对比:       simulate, register with the selected methods, TRE + x/y/z errors
Tab 2 配准误差→xyz:   x/y/z error of isolated molecules for known registration errors
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import tkinter as tk  # noqa: E402
from tkinter import ttk, filedialog, messagebox  # noqa: E402

from matplotlib.figure import Figure  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402

from silmreg import simulation as S  # noqa: E402
from silmreg import benchmark as BM  # noqa: E402
from silmreg.presets import paper_presets, PAPER_SEED  # noqa: E402

CUSTOM = '自定义 / custom'


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('SiLM 多视场配准仿真对比 / multi-FOV registration benchmark')
        self.geometry('1280x860')
        self.q = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None
        self.presets = paper_presets()
        self.v = {}
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True)
        self.tab1 = ttk.Frame(nb); self.tab2 = ttk.Frame(nb)
        nb.add(self.tab1, text='方法对比 / method comparison')
        nb.add(self.tab2, text='配准误差 → xyz 误差 / registration error → xyz')
        self._build_tab1()
        self._build_tab2()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ helpers
    def _var(self, key, value, kind=tk.StringVar):
        self.v[key] = kind(value=value)
        return self.v[key]

    def _row(self, parent, r, label, *keys_values, width=8):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky='w', padx=4, pady=2)
        for j, (k, val) in enumerate(keys_values):
            ttk.Entry(parent, textvariable=self._var(k, val), width=width).grid(row=r, column=1 + j, sticky='w', padx=2)

    def _f(self, k):
        return float(self.v[k].get())

    def _i(self, k):
        return int(float(self.v[k].get()))

    # ------------------------------------------------------------------ tab 1
    def _build_tab1(self):
        left = ttk.Frame(self.tab1); left.pack(side='left', fill='y', padx=6, pady=6)
        right = ttk.Frame(self.tab1); right.pack(side='left', fill='both', expand=True, padx=6, pady=6)

        g = ttk.LabelFrame(left, text='预设条件（论文） / preset'); g.pack(fill='x', pady=3)
        self.preset_cb = ttk.Combobox(g, values=[CUSTOM] + [p[0] for p in self.presets], width=44, state='readonly')
        self.preset_cb.current(3)                     # medium condition
        self.preset_cb.pack(padx=4, pady=3)
        self.preset_cb.bind('<<ComboboxSelected>>', lambda e: self._apply_preset())

        g = ttk.LabelFrame(left, text='方法 / methods'); g.pack(fill='x', pady=3)
        for k, lab, val in (('m_pairs', '经典配对 (classic pairing)', True), ('m_gmm', '精度加权 GMM', True),
                            ('m_network', '单帧网络 (deep learning, 1 frame)', True),
                            ('m_network200', '200帧网络 (deep learning, 200 frames)', True)):
            ttk.Checkbutton(g, text=lab, variable=self._var(k, val, tk.BooleanVar)).pack(anchor='w', padx=4)
        f = ttk.Frame(g); f.pack(anchor='w', padx=4)
        ttk.Label(f, text='GMM 初值:').pack(side='left')
        self._var('gmm_init', 'coarse')
        ttk.Radiobutton(f, text='粗配准', value='coarse', variable=self.v['gmm_init']).pack(side='left')
        ttk.Radiobutton(f, text='经典配对结果', value='pairs', variable=self.v['gmm_init']).pack(side='left')

        g = ttk.LabelFrame(left, text='成像条件 / imaging condition'); g.pack(fill='x', pady=3)
        c = S.Condition()
        self._row(g, 0, '帧数 frames', ('frames', c.frames))
        self._row(g, 1, '每帧分子数 min / max', ('mol_lo', c.molecules[0]), ('mol_hi', c.molecules[1]))
        self._row(g, 2, '每分子总光子数 min / max', ('ph_lo', c.photons[0]), ('ph_hi', c.photons[1]))
        self._row(g, 3, '调制深度 m', ('m', c.m))
        self._row(g, 4, '背景 光子/像素 min / max', ('bg_lo', c.background[0]), ('bg_hi', c.background[1]))
        self._row(g, 5, '读出噪声 e⁻（sCMOS 为中位数）', ('read', c.read_noise))
        ttk.Label(g, text='相机模型 camera').grid(row=6, column=0, sticky='w', padx=4)
        self._var('camera', c.camera)
        ttk.Combobox(g, textvariable=self.v['camera'], values=['simple', 'scmos'], width=8,
                     state='readonly').grid(row=6, column=1, sticky='w', padx=2)
        self._row(g, 7, 'PSF σ (px) min / max', ('psf_lo', c.psf_sigma[0]), ('psf_hi', c.psf_sigma[1]))
        self._row(g, 8, '近邻分子比例 (0-1)', ('pairs_frac', c.close_pair_fraction))
        self._row(g, 9, '真值：最大平移 (px)', ('max_shift', c.max_shift_px))
        self._row(g, 10, '真值：旋转 sd (°)', ('rot_sd', c.rot_sd_deg))
        self._row(g, 11, '真值：缩放 sd（对数）', ('scale_sd', c.scale_sd))

        g = ttk.LabelFrame(left, text='算法参数 / algorithm'); g.pack(fill='x', pady=3)
        self._row(g, 0, '检测阈值 k（中位数 + k·MAD）', ('k_sigma', 3.0))
        self._row(g, 1, 'GMM 核系数 c', ('gmm_c', 3.0))
        self._row(g, 2, 'GMM σ0 (px，仿真中为 0)', ('sigma0', 0.0))

        g = ttk.LabelFrame(left, text='运行 / run'); g.pack(fill='x', pady=3)
        self._row(g, 0, '重复次数 repetitions', ('reps', 20))
        self._row(g, 1, '随机种子 seed', ('seed', PAPER_SEED), width=10)
        self._row(g, 2, '分子 / 噪声子种子', ('mol_key', 2), ('noise_key', 2))
        ttk.Label(g, text='设备 device').grid(row=3, column=0, sticky='w', padx=4)
        self._var('device', 'cuda')
        ttk.Combobox(g, textvariable=self.v['device'], values=['cuda', 'cpu'], width=8,
                     state='readonly').grid(row=3, column=1, sticky='w', padx=2)
        ttk.Checkbutton(g, text='计算 x/y/z 定位误差', variable=self._var('xyz', True, tk.BooleanVar)).grid(
            row=4, column=0, columnspan=3, sticky='w', padx=4)
        ttk.Label(g, text='输出文件夹 output').grid(row=5, column=0, sticky='w', padx=4)
        self._var('outdir', str(ROOT / 'results'))
        ttk.Entry(g, textvariable=self.v['outdir'], width=30).grid(row=6, column=0, columnspan=2, sticky='w', padx=4)
        ttk.Button(g, text='…', width=3, command=lambda: self._browse('outdir')).grid(row=6, column=2, sticky='w')

        b = ttk.Frame(left); b.pack(fill='x', pady=6)
        self.run_btn = ttk.Button(b, text='运行 Run', command=self._run1); self.run_btn.pack(side='left', padx=3)
        ttk.Button(b, text='停止 Stop', command=self._stop).pack(side='left', padx=3)
        ttk.Button(b, text='打开结果 Open', command=lambda: self._open(self.last_out1)).pack(side='left', padx=3)
        self.last_out1 = None
        self.pb1 = ttk.Progressbar(left, length=320); self.pb1.pack(pady=3)

        # right side: summary tables, figure, log
        cols = ('method', 'n', 'median', 'iqr', 'fail', 'sec', 'x', 'y', 'z', 'dx', 'dy', 'dz')
        heads = ('方法', 'n', 'TRE中位数', '四分位区间', '失败', '耗时s', 'x RMS', 'y RMS', 'z RMS',
                 'Δx(配准)', 'Δy(配准)', 'Δz(配准)')
        self.tree1 = ttk.Treeview(right, columns=cols, show='headings', height=6)
        for cname, h in zip(cols, heads):
            self.tree1.heading(cname, text=h)
            self.tree1.column(cname, width=78, anchor='center')
        self.tree1.column('method', width=110)
        self.tree1.pack(fill='x')
        ttk.Label(right, text='TRE 与 x/y/z 误差单位均为 nm；失败 = TRE > 0.5 px；Δ 为相对真值变换的额外误差',
                  foreground='#555').pack(anchor='w')
        self.fig1 = Figure(figsize=(8.2, 3.3), dpi=100)
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=right)
        self.canvas1.get_tk_widget().pack(fill='both', expand=False, pady=4)
        self.log1 = tk.Text(right, height=16, font=('Consolas', 9)); self.log1.pack(fill='both', expand=True)
        self._apply_preset()

    def _apply_preset(self):
        i = self.preset_cb.current()
        if i <= 0:
            return
        lab, c, mk, nk = self.presets[i - 1]
        vals = dict(frames=c.frames, mol_lo=c.molecules[0], mol_hi=c.molecules[1], ph_lo=c.photons[0],
                    ph_hi=c.photons[1], m=c.m, bg_lo=c.background[0], bg_hi=c.background[1], read=c.read_noise,
                    camera=c.camera, psf_lo=c.psf_sigma[0], psf_hi=c.psf_sigma[1], pairs_frac=c.close_pair_fraction,
                    max_shift=c.max_shift_px, rot_sd=c.rot_sd_deg, scale_sd=c.scale_sd, seed=PAPER_SEED,
                    mol_key=mk, noise_key=nk)
        for k, val in vals.items():
            self.v[k].set(val)

    def _condition(self):
        return S.Condition(frames=self._i('frames'), molecules=(self._i('mol_lo'), self._i('mol_hi')),
                           photons=(self._f('ph_lo'), self._f('ph_hi')), m=self._f('m'),
                           background=(self._f('bg_lo'), self._f('bg_hi')), psf_sigma=(self._f('psf_lo'), self._f('psf_hi')),
                           close_pair_fraction=self._f('pairs_frac'), camera=self.v['camera'].get(),
                           read_noise=self._f('read'), max_shift_px=self._f('max_shift'),
                           rot_sd_deg=self._f('rot_sd'), scale_sd=self._f('scale_sd'))

    def _check_condition(self, c):
        errs = []
        if c.frames < 1: errs.append('帧数必须 ≥ 1')
        if c.molecules[0] < 0 or c.molecules[1] < c.molecules[0]: errs.append('分子数范围不正确')
        if c.photons[0] <= 0 or c.photons[1] < c.photons[0]: errs.append('光子数范围不正确')
        if not 0 <= c.m <= 1: errs.append('m 必须在 0 到 1 之间')
        if c.background[0] < 0 or c.background[1] < c.background[0]: errs.append('背景范围不正确')
        if c.read_noise < 0: errs.append('读出噪声不能为负')
        if c.psf_sigma[0] <= 0 or c.psf_sigma[1] < c.psf_sigma[0]: errs.append('PSF σ 范围不正确')
        if not 0 <= c.close_pair_fraction <= 1: errs.append('近邻比例必须在 0 到 1 之间')
        return errs

    def _run1(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            cond = self._condition()
            methods = [m for m in ('pairs', 'gmm', 'network', 'network200') if self.v['m_' + m].get()]
            errs = self._check_condition(cond)
            if not methods: errs.append('请至少选择一种方法')
            if self._i('reps') < 1: errs.append('重复次数必须 ≥ 1')
            if errs:
                messagebox.showerror('参数错误', '\n'.join(errs)); return
            name = time.strftime('%Y%m%d_%H%M%S') + '_compare'
            s = BM.RunSettings(condition=cond.to_dict(), methods=methods, reps=self._i('reps'), seed=self._i('seed'),
                               mol_key=self._i('mol_key'), noise_key=self._i('noise_key'),
                               gmm_init=self.v['gmm_init'].get(), k_sigma=self._f('k_sigma'), gmm_c=self._f('gmm_c'),
                               gmm_sigma0_px=self._f('sigma0'), xyz=self.v['xyz'].get(),
                               device=self.v['device'].get(), output=str(Path(self.v['outdir'].get()) / name),
                               name=self.preset_cb.get())
        except ValueError as e:
            messagebox.showerror('参数错误', f'请检查输入的数字：{e}'); return
        self.last_out1 = s.output
        self.log1.delete('1.0', 'end'); self.tree1.delete(*self.tree1.get_children()); self.pb1['value'] = 0
        self._start(lambda: BM.run_benchmark(s, log=lambda m: self.q.put(('log1', m)),
                                             progress=lambda f: self.q.put(('pb1', f)), cancel=self.cancel),
                    'done1')

    # ------------------------------------------------------------------ tab 2
    def _build_tab2(self):
        left = ttk.Frame(self.tab2); left.pack(side='left', fill='y', padx=6, pady=6)
        right = ttk.Frame(self.tab2); right.pack(side='left', fill='both', expand=True, padx=6, pady=6)
        ttk.Label(left, text='成像条件取自“方法对比”页的设置。\n真值变换上叠加长度为 d、方向随机的平移，\n'
                             '因而 TRE = d；计算孤立分子的 x/y/z 误差。', justify='left').pack(anchor='w', pady=4)
        g = ttk.LabelFrame(left, text='设置 / settings'); g.pack(fill='x')
        ttk.Label(g, text='配准误差 d 列表 (nm)').grid(row=0, column=0, sticky='w', padx=4)
        self._var('dlist', ', '.join(f'{d:g}' for d in BM.D_LIST_NM))
        ttk.Entry(g, textvariable=self.v['dlist'], width=34).grid(row=1, column=0, columnspan=3, sticky='w', padx=4)
        self._row(g, 2, '每个 d 的随机方向数', ('ndir', 8))
        self._row(g, 3, '重复次数', ('reps2', 20))
        self._row(g, 4, '随机种子', ('seed2', 20261218), width=10)
        b = ttk.Frame(left); b.pack(fill='x', pady=6)
        ttk.Button(b, text='运行 Run', command=self._run2).pack(side='left', padx=3)
        ttk.Button(b, text='停止 Stop', command=self._stop).pack(side='left', padx=3)
        ttk.Button(b, text='打开结果 Open', command=lambda: self._open(self.last_out2)).pack(side='left', padx=3)
        self.last_out2 = None
        self.pb2 = ttk.Progressbar(left, length=320); self.pb2.pack(pady=3)
        cols = ('d', 'x', 'y', 'z', 'dx', 'dy', 'dz', 'n')
        heads = ('d (nm)', 'x RMS', 'y RMS', 'z RMS', 'Δx(配准)', 'Δy(配准)', 'Δz(配准)', '分子数')
        self.tree2 = ttk.Treeview(right, columns=cols, show='headings', height=11)
        for cname, h in zip(cols, heads):
            self.tree2.heading(cname, text=h); self.tree2.column(cname, width=90, anchor='center')
        self.tree2.pack(fill='x')
        self.fig2 = Figure(figsize=(8.2, 3.3), dpi=100)
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=right)
        self.canvas2.get_tk_widget().pack(fill='both', pady=4)
        self.log2 = tk.Text(right, height=12, font=('Consolas', 9)); self.log2.pack(fill='both', expand=True)

    def _run2(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            cond = self._condition()
            errs = self._check_condition(cond)
            d_list = [float(x) for x in self.v['dlist'].get().replace('，', ',').split(',') if x.strip()]
            if not d_list or min(d_list) < 0: errs.append('d 列表不正确')
            if errs:
                messagebox.showerror('参数错误', '\n'.join(errs)); return
            ndir, reps, seed = self._i('ndir'), self._i('reps2'), self._i('seed2')
        except ValueError as e:
            messagebox.showerror('参数错误', f'请检查输入的数字：{e}'); return
        out = str(Path(self.v['outdir'].get()) / (time.strftime('%Y%m%d_%H%M%S') + '_reg_error'))
        self.last_out2 = out
        self.log2.delete('1.0', 'end'); self.tree2.delete(*self.tree2.get_children()); self.pb2['value'] = 0
        self._start(lambda: BM.run_reg_error_sweep(cond.to_dict(), d_list, reps, ndir, seed, out,
                                                   log=lambda m: self.q.put(('log2', m)),
                                                   progress=lambda f: self.q.put(('pb2', f)), cancel=self.cancel),
                    'done2')

    # ------------------------------------------------------------------ worker plumbing
    def _start(self, fn, tag):
        self.cancel.clear()

        def work():
            try:
                res = fn()
                self.q.put((tag, res))
            except BM.Cancelled:
                self.q.put(('log1' if tag == 'done1' else 'log2', '已停止 / stopped'))
            except Exception:  # noqa: BLE001
                self.q.put(('log1' if tag == 'done1' else 'log2', traceback.format_exc()))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _stop(self):
        self.cancel.set()

    def _poll(self):
        try:
            while True:
                tag, val = self.q.get_nowait()
                if tag in ('log1', 'log2'):
                    w = self.log1 if tag == 'log1' else self.log2
                    w.insert('end', str(val) + '\n'); w.see('end')
                elif tag == 'pb1':
                    self.pb1['value'] = 100 * val
                elif tag == 'pb2':
                    self.pb2['value'] = 100 * val
                elif tag == 'done1':
                    self._show1(val)
                elif tag == 'done2':
                    self._show2(val)
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def _show1(self, res):
        xyz = {r['method']: r for r in res['xyz']}
        f = lambda v: f'{v:.2f}'
        if 'truth' in xyz:
            r = xyz['truth']
            self.tree1.insert('', 'end', values=('真值变换', '', '0', '', '', '', f(r['x_rmse_nm']), f(r['y_rmse_nm']),
                                                 f(r['z_rmse_nm']), '0', '0', '0'))
        for r in res['summary']:
            x = xyz.get(r['method'])
            vals = [r['label'], r['n'], f(r['median_nm']), f'{r["q1_nm"]:.2f}–{r["q3_nm"]:.2f}', r['failures'],
                    f(r['median_seconds'])]
            vals += [f(x[k]) for k in ('x_rmse_nm', 'y_rmse_nm', 'z_rmse_nm', 'dx_reg_rmse_nm', 'dy_reg_rmse_nm',
                                       'dz_reg_rmse_nm')] if x else [''] * 6
            self.tree1.insert('', 'end', values=vals)
        methods = [r['method'] for r in res['summary']]
        BM.plot_benchmark(None, methods, res['tre'], res['xyz'], fig=self.fig1)
        self.canvas1.draw()

    def _show2(self, res):
        for r in res['rows']:
            self.tree2.insert('', 'end', values=(f'{r["d_nm"]:g}',) + tuple(
                f'{r[k]:.2f}' for k in ('x_rmse_nm', 'y_rmse_nm', 'z_rmse_nm', 'dx_reg_rmse_nm', 'dy_reg_rmse_nm',
                                        'dz_reg_rmse_nm')) + (r['n_xy'],))
        BM.plot_reg_error(None, res['rows'], fig=self.fig2)
        self.canvas2.draw()

    def _browse(self, key):
        d = filedialog.askdirectory(initialdir=self.v[key].get())
        if d:
            self.v[key].set(d)

    def _open(self, path):
        if not path or not Path(path).exists():
            messagebox.showinfo('提示', '还没有结果'); return
        if sys.platform.startswith('win'):
            os.startfile(path)  # noqa: S606
        elif sys.platform == 'darwin':
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')


if __name__ == '__main__':
    App().mainloop()
