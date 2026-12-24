# Authors: Hangfeng, Wei
"""
所有可调参数。训练前请按你的实验条件修改 SimConfig（或写一个 JSON，见 configs/）。
关键原则：仿真越接近真实数据（光子数、背景、PSF 宽度、分子密度、配准范围、相机噪声），
训练出的模型在真实数据上越好用。
"""
import json
from dataclasses import dataclass, field, asdict, fields


@dataclass
class SimConfig:
    # ---- 图像 ----
    img_size: int = 64              # 训练时每个 FOV 的边长（像素）。应用时网络会在 FOV 中心裁出这么大的区域
    n_fov: int = 3                  # FOV1, FOV2(参考), FOV3
    ref_index: int = 1              # 0-based，FOV2 为参考

    # ---- 分子密度：每张 FOV 的分子数，在 [min, max] 上对数均匀采样，覆盖低/高密度 ----
    n_emitters_min: int = 2
    n_emitters_max: int = 60        # 64x64、100 nm 像素 ≈ 41 µm² -> 最高约 1.5 个/µm²
    p_low_density: float = 0.3      # 额外 30% 的样本强制落在低密度区间
    low_density_max: int = 8

    # ---- 总光子数：截断对数正态，500~10000，峰值约 1500 ----
    photons_median: float = 1500.0
    photons_log_sigma: float = 0.55
    photons_min: float = 500.0
    photons_max: float = 10000.0
    # 三个 FOV 间的光子分配：Dirichlet(alpha)。alpha=1 即均匀随机分配，Σ 严格等于总光子数
    split_alpha: float = 1.0

    # ---- PSF：积分二维高斯，同一分子三个 FOV 的 sigma 相同，不同分子不同 ----
    sigma_min: float = 1.0
    sigma_max: float = 2.0

    # ---- 背景与相机噪声（单位：光子）----
    bg_min: float = 5.0
    bg_max: float = 60.0
    bg_per_fov_jitter: float = 0.2  # 三个 FOV 背景的相对差异
    read_noise: float = 1.5         # 读出噪声（光电子），sCMOS 约 1~2；EMCCD 经增益后可设 ~0
    emccd_excess_noise: bool = False  # EMCCD：打开后加入倍增过剩噪声（方差约翻倍）
    input_scale: float = 50.0       # 网络输入 = 光子图 / input_scale（训练与应用必须一致）

    # ---- 配准参数范围（FOV2 -> FOV_k）。真实系统超出此范围时，应用脚本会先做粗平移 ----
    max_shift: float = 6.0          # 像素
    max_scale_dev: float = 0.03     # sx, sy ∈ [1-0.03, 1+0.03]
    max_rot_deg: float = 3.0        # 度

    # ---- 检测标签 ----
    det_min_photons: float = 60.0   # 某 FOV 分到的光子少于此值视为不可见（loss 中忽略）


@dataclass
class TrainConfig:
    device: str = "cuda"
    batch_size: int = 16
    lr: float = 3e-4
    det_steps: int = 30000
    reg_steps: int = 30000
    joint_steps: int = 10000
    reg_input: str = "maps"         # "maps": 两阶段（推荐）; "raw": 端到端对照
    n_cascade: int = 3
    det_base: int = 48              # 检测 UNet 基础通道数
    reg_base: int = 32              # 配准 CNN 基础通道数
    amp: bool = True                # GPU 上用混合精度加速
    log_every: int = 200
    val_every: int = 2000           # 每隔多少步在固定验证集上评测一次
    save_every: int = 5000
    save_dir: str = "checkpoints"
    seed: int = 0
    sim: SimConfig = field(default_factory=SimConfig)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        sim = SimConfig(**{k: v for k, v in d.pop("sim", {}).items() if k in {f.name for f in fields(SimConfig)}})
        known = {f.name for f in fields(cls)} - {"sim"}
        return cls(sim=sim, **{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
