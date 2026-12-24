# SiLM 多视场配准 / Multi-FOV registration for modulated SMLM (SiLM)

本仓库是论文《调制型SMLM多通道配准》的仿真与方法对比代码，包括：

- SiLM 三视场图像仿真（正弦调制照明，三相位，128 × 128 像素）；
- 四种配准方法：经典点配对、定位精度加权的 GMM，以及两种深度学习网络（单帧网络、200 帧网络）；
- 评价指标：目标配准误差（TRE），以及配准后孤立分子的 x、y、z 定位误差；
- 复现论文图 4、表 1（不同分子密度、光子数和调制深度下的 TRE 与显著性检验）、表 2（消融分析）和图 5（配准误差向三维定位的传递）的脚本与数据；
- 图形界面，可自选方法和成像参数做对比。

This repository contains the simulation and comparison code of the manuscript on multi-channel registration for modulated SMLM (SiLM). It simulates SiLM three-FOV image stacks, registers them with classic point pairing, the localization-precision-weighted GMM and two deep-learning networks, and evaluates the target registration error (TRE) and the x/y/z error of isolated molecules. Scripts and data to reproduce Fig. 4, Table 1, Table 2 and Fig. 5 of the manuscript are included.

> **深度学习网络的权重不在仓库中**，见 [`weights/README.md`](weights/README.md)。只用经典配对和 GMM 时不需要权重。
> **The network weights are not included** (see `weights/README.md`); they are not needed for classic pairing and GMM.

---

## 目录 / Contents

1. [目录结构](#1-目录结构--layout)
2. [安装](#2-安装--installation)
3. [快速开始：图形界面与命令行](#3-快速开始--quick-start)
4. [复现论文结果](#4-复现论文结果--reproducing-the-manuscript)
5. [方法说明](#5-方法说明--methods)
6. [输出文件](#6-输出文件--outputs)
7. [可复现性说明](#7-可复现性说明--reproducibility)
8. [引用与许可](#8-引用与许可--citation-and-license)

## 1. 目录结构 / Layout

```
registration_ui.py            图形界面 / GUI
run_benchmark.py              命令行 / command line
run_ui.bat                    Windows 下双击启动图形界面
requirements.txt
silmreg/                      核心代码 / core package
  simulation.py               SiLM 三视场图像仿真、真值变换、TRE
  localization.py             检测（中位数 + k·MAD）与积分高斯泊松最大似然定位
  coarse.py                   粗配准（点云直方图相位相关 + 旋转/缩放搜索）
  pairing.py                  经典点配对（RANSAC + 同帧互为最近邻 + 最小二乘）
  gmm.py                      定位精度加权 GMM
  evaluation.py               x/y/z 误差（孤立分子）
  benchmark.py                一次对比实验的完整流程、统计与作图
  presets.py                  论文中的仿真条件与随机种子
  network/                    深度学习网络（模型、多帧扩展、推理）
paper/                        复现图 4、表 1、图 5
  reproduce_table1.py         用论文的种子重跑 13 个条件
  stats_table1.py             中位数 [四分位区间]、配对 Wilcoxon 检验 + Holm 校正
  fig4.py  fig5.py            作图
  arialize.py                 把 PDF 中的 Liberation Sans 字体名改为 Arial，便于在 Illustrator 中编辑
  data/table1_tre.csv         论文图 4 / 表 1 所用的 TRE（每个条件、每种方法 40 个值）
  data/fig5_reg_error_vs_z.csv  论文图 5 所用的数据
ablation/                     复现表 2（消融分析）
  registration_benchmark.py   点云层面的仿真：五种方法 × 多个情形
  table2.py                   从结果中整理出表 2
tools/
  reg_error_vs_z_merged.py    图 5 的仿真：单个分子，给定配准误差下 x/y/z 的精度和准确度随 z 的变化
weights/                      网络权重（不在仓库中）
```

## 2. 安装 / Installation

需要 Python ≥ 3.9。有 NVIDIA GPU 时用 CUDA 运行更快；没有 GPU 时加 `--device cpu`（图形界面里选 cpu），图像仿真和定位会慢很多。

```bash
git clone <this repository>
cd SiLM_MultiFOV_Registration
pip install -r requirements.txt
# GPU 版 PyTorch 请按 https://pytorch.org 选择对应的 CUDA 版本安装
```

作者使用的环境：Windows 10，Python 3.10，numpy 2.2，scipy 1.15，pandas 2.2，torch 2.5.1 + CUDA 12，opencv-python 4.13，matplotlib 3.10，RTX 4090。

## 3. 快速开始 / Quick start

### 图形界面 / GUI

```bash
python registration_ui.py          # Windows 下也可以双击 run_ui.bat
```

**“方法对比”页**

- **预设条件**：可直接选论文中的仿真条件。选中后成像参数和随机种子都设为论文的值。选“自定义”则可自由修改。
  - 预设列表中还有 sCMOS 背景和读出噪声两组条件，它们不在论文中，仅供参考。
- **方法**：经典配对、精度加权 GMM、单帧网络、200 帧网络，可任选几种。GMM 默认从粗配准结果出发，也可改为从经典配对结果出发。
- **成像条件**：帧数、每帧分子数、每分子总光子数（三个视场之和）、调制深度 m、背景（光子/像素）、读出噪声（e⁻）、相机模型、PSF σ、近邻分子比例、真值变换范围。
  - 相机模型 `simple` 为泊松噪声加高斯读出噪声；`scmos` 为逐像素读噪图、偏置和热像素。
- **算法参数**：检测阈值 k（中位数 + k·MAD，默认 3）、GMM 核系数 c（默认 3）、GMM 精度下限 σ0（默认 0）。
- **运行**：重复次数、随机种子、设备（cuda/cpu）、是否计算 x/y/z 误差、输出文件夹。

运行结束后，界面上显示汇总表和图，日志中有方法之间的配对 Wilcoxon 检验结果。

**“配准误差 → xyz 误差”页**：在真值变换上叠加长度为 d、方向随机的平移（TRE = d），计算孤立分子的 x/y/z 误差。这是论文早期版本的分析，修改稿中改用 `tools/reg_error_vs_z_merged.py`（图 5）。

### 命令行 / Command line

```bash
python run_benchmark.py --list-presets                    # 列出预设条件
python run_benchmark.py --preset 2 --reps 20               # 论文的中等条件，四种方法
python run_benchmark.py --methods pairs,gmm --frames 200 --molecules 10 20 \
       --photons 800 1500 --m 0.9 --background 10 50 --read-noise 1.5 --reps 20 --out results/custom
python run_benchmark.py --help                             # 全部参数
```

## 4. 复现论文结果 / Reproducing the manuscript

### 图 4 和表 1：不同分子密度、光子数和调制深度下的 TRE

论文所用的数据在 `paper/data/table1_tre.csv` 中，可以直接重新统计和作图：

```bash
python paper/stats_table1.py        # -> paper/output/table1.csv（表 1）, tests.csv（全部检验）
python paper/fig4.py                # -> paper/output/Fig4_TRE.png / .pdf（加 --ai 另存可编辑的 .ai）
```

也可以从头重新仿真（13 个条件 × 20 次重复 × 2 个待配准视场，需要网络权重）：

```bash
python paper/reproduce_table1.py --out results/table1 --device cuda
python paper/stats_table1.py results/table1/table1_tre.csv --out results/table1
python paper/fig4.py results/table1/table1_tre.csv --tests results/table1/tests.csv --out results/table1
```

不用网络时可加 `--methods pairs,gmm`；`--rows 0,1,2` 只跑部分条件，编号见 `run_benchmark.py --list-presets`。

**统计方法**：同一次仿真中各方法处理的是同一批图像，每个待配准视场对每种方法各给出一个 TRE。因此用双侧配对 Wilcoxon 符号秩检验比较 GMM 与其他各方法（n = 40）。同一组比较（例如经典配对 vs GMM）在 13 个条件上的 p 值用 Holm 方法校正。

### 表 2：消融分析

```bash
python ablation/registration_benchmark.py --out results/ablation --reps 60
python ablation/table2.py results/ablation/sim_summary.csv     # -> results/ablation/table2.csv
```

只用 CPU，60 次重复约 3～4 min，得到的数值与论文表 2 完全一致。

- 这一部分直接在定位点层面仿真，不生成图像，用来把“精度加权”和“软对应（不预先确定点对）”两个因素分开。
- 五种方法：
  - `pair`：经典配对（等权最小二乘）；
  - `pair_ransac`：配对 + RANSAC；
  - `pair_w`：加权配对，权重为 1/(σᵢ² + σⱼ²)；
  - `gmm_eq`：等宽 GMM，所有分量取同一宽度；
  - `gmm`：精度加权 GMM。
- 情形 S1–S6：调制深度、密度、漏检与误检、短时间窗口、配准误差对 z 的影响、精度下限 σ0。
- 表 2 取其中 4 个点：S1 中 m = 0.9，S2 中每帧 250 个分子，S3 中 30% 漏检 + 50% 误检，S4 中 10 帧。
- 脚本还会输出用真实对应关系和真实方差得到的最优结果（`oracle`），作为参考。
- 加 `--realdata DIR` 可对实验数据计算分半重复性和闭环误差。`DIR` 中需有 `localizations_fov1/2/3.csv`（列：frame, x, y, N, bg, sx, sy）和 `group_parameters.csv`。

### 图 5：配准误差对 x、y、z 定位的影响

```bash
python paper/fig5.py                # 用 paper/data/fig5_reg_error_vs_z.csv 作图
# 重新仿真（RTX 4090 上约 2 h）：
python tools/reg_error_vs_z_merged.py --device cuda --photons 1000 --background 10 --read-noise 1.5 \
       --m 0.9 --z 0 250 5 --d-list 1 10 20 50 100 --n 20000 --ndir 8 --out results/fig5
python paper/fig5.py results/fig5/reg_error_vs_z_merged.csv --out results/fig5
```

- 单个分子，三个视场总光子数 1000，背景每像素 10 个光子，m = 0.9，z 取 0～250 nm、步长 5 nm，每个 z 重复 20000 次。
- 视场 1、3 的处理变换在真值上叠加长度为 d、方向随机的平移，使 TRE = d。
- 每次先把三个视场合并，拟合 x、y 和 PSF 宽度；再固定这三个参数，拟合各视场的光子数，解调得到 z。
- 精度为多次重复的标准差，准确度为平均值与真值之差的绝对值。

## 5. 方法说明 / Methods

**仿真**（`silmreg/simulation.py`）

- 三个视场，128 × 128 像素，像素 133.33 nm；视场 2 为参考视场。
- 每个分子的光子按 $N_k = \frac{N_t}{3}[1 - m\cos(2\pi z/240\,\mathrm{nm} + \varphi_k)]$ 分到三个视场，$\varphi_k = 0, 2\pi/3, 4\pi/3$。
- PSF 为积分二维高斯，σ 为 1.0～1.5 像素；每个视场每帧有恒定背景。
- 真值变换为绕视场中心的相似变换：平移在 ±1.5 像素内均匀分布，旋转标准差 0.2°，缩放标准差 0.2%。
- 每次配准用 200 帧。
- 每帧 20 个分子以上的两个密度条件中，30% 的分子与相邻分子相距 0.5～2.5 像素。

**定位**（`silmreg/localization.py`）：高斯平滑后取 5 × 5 局部极大值，阈值为中位数 + 3·MAD；在 11 × 11 像素 ROI 内做积分高斯的泊松最大似然拟合；定位精度按 Mortensen 公式计算。

**粗配准**（`silmreg/coarse.py`）：两团点云二维直方图的相位相关得到平移，再在 ±3°、0.97～1.03 倍范围内搜索旋转和缩放。GMM 和经典配对都从这一结果出发。

**经典配对**（`silmreg/pairing.py`）：在 3 像素半径内建立同帧候选点对，用 RANSAC（阈值 0.5 像素）估计相似变换；再迭代同帧互为最近邻配对（半径 1.5、1.0、0.7 像素），每轮做最小二乘。

**精度加权 GMM**（`silmreg/gmm.py`）：参考视场的定位点构成高斯混合模型，只对同一帧中的点对求和：

$$E(\mathbf q) = -\sum_f\sum_{j\in\mathcal M_f}\sum_{i\in\mathcal R_f}\exp\left[-\frac{\|T_{\mathbf q}(\mathbf m_j)-\mathbf r_i\|^2}{2s_{ij}^2}\right],\qquad s_{ij}^2 = c^2(\sigma_i^2+\sigma_j^2)+\kappa^2$$

- σ 为两点的定位精度，c = 3。
- κ 依次退火为 2、1、0.5、0.25、0 倍 PSF 宽度。
- 用 L-BFGS-B 求解。

**深度学习网络**（`silmreg/network/`）：U-Net 结构的配准特征检测模块加配准参数预测模块。单帧网络每帧估计一次，取全部帧的中位数；200 帧网络在回归前对 200 帧的特征取平均。两个网络只支持 128 × 128 输入。

**评价**（`silmreg/evaluation.py`）

- **TRE**：在覆盖整个视场的 16 × 16 网格点上，计算估计变换与真实变换映射结果之差的均方根。网格点是虚拟点，不含定位误差；TRE 大于 0.5 像素计为失败。
- **x/y/z 误差**：只用孤立分子（4 像素内无其他分子，距边缘不少于 6 像素）。

## 6. 输出文件 / Outputs

`run_benchmark.py`、图形界面和 `reproduce_table1.py` 每次运行在输出文件夹下生成：

| 文件 | 内容 |
|---|---|
| `settings.json` | 全部参数，可用于复现 |
| `trials.csv` | 每次重复 × 每个待配准视场 × 每种方法一行：TRE、是否失败、耗时、定位点数、x/y/z 误差 |
| `summary.csv` | 每种方法的 TRE 中位数、四分位区间、均值、RMS、失败次数、耗时中位数 |
| `xyz_summary.csv` | 孤立分子的 x、y、z RMS 误差，以及配准引起的部分 |
| `stats.csv` | 本次运行中各方法两两的配对 Wilcoxon 检验（Holm 校正） |
| `tre_xyz.png` | TRE 分布与 x/y/z 误差图 |

## 7. 可复现性说明 / Reproducibility

- 选择论文的预设条件时，随机种子与论文相同，仿真图像逐像素一致。
- 在作者的电脑上（RTX 4090，Python 3.10，torch 2.5.1），逐个比较了表 1 中 9 个条件的每次重复、每个视场：四种方法的 TRE 与论文原始代码的差值为 0。
- 表 2 的消融脚本在另一台电脑（Linux，CPU）上重跑，结果与论文表 2 的数值完全一致。
- `paper/data/table1_tre.csv` 由论文原始代码生成；用 `stats_table1.py` 重新统计得到的中位数、四分位区间和 Holm 校正后的 p 值与论文表 1 一致。
- 换用其他 GPU、CPU 或库版本时，结果可能有很小的数值差异。

## 8. 引用与许可 / Citation and License

如果使用本代码，请引用：

> 周天顺, 李航锋, 汪唯. 调制型SMLM多通道配准[J]. 光学学报（修改中）.

本代码及其文档按以下自定义许可协议提供。该协议禁止 Anthropic PBC 及其关联方访问、复制或使用本代码，也禁止将本代码或文档提交给 Claude 进行处理、分析、训练或评估。除上述限制外，其他用户可按协议规定使用、修改和分发本代码。完整条款见项目根目录中的 `LICENSE` 文件。

This code and its documentation are made available under the following custom license. The license prohibits Anthropic PBC and its affiliates from accessing, copying, or using the code, and prohibits submitting the code or documentation to Claude for processing, analysis, training, or evaluation. Subject to these restrictions, other users may use, modify, and distribute the code as permitted by the license. See the `LICENSE` file in the project root for the full terms.


