# Authors: Hangfeng, Wei
"""
模型：
  1) Detector    —— DECODE 风格逐像素检测网络，三个 FOV 共享权重。
                    输出：概率 p、亚像素偏移 dx/dy、光子数 N、sigma、背景 bg
  2) soft_density —— 把 (p, dx, dy) 可微地“溅射”成亚像素精度的密度图，可以被
                    grid_sample 正确地变形（偏移图本身不能直接变形）
  3) RegNet      —— 级联配准网络：输入 (变形后的 moving, fixed) -> 残差变换，
                    T = T_0 ∘ δ_1 ∘ δ_2 ...；FOV1->FOV2 与 FOV3->FOV2 共享权重
  4) ThreeFOVRegistration —— 把以上组合起来，输出 FOV1、FOV3 的 5 个配准参数
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transforms import (params_to_matrix, matrix_to_params, identity_params,
                         warp_to_reference)


# ----------------------------------------------------------------------------- 基础模块
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ELU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ELU(inplace=True),
    )


def coord_channels(B, H, W, device, dtype):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, H, device=device, dtype=dtype),
                            torch.linspace(-1, 1, W, device=device, dtype=dtype), indexing="ij")
    return torch.stack([xs, ys], 0)[None].expand(B, -1, -1, -1)


class UNet(nn.Module):
    def __init__(self, cin, cout, base=48, depth=3):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.inc = conv_block(cin, chs[0])
        self.downs = nn.ModuleList([conv_block(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2)
                                  for i in reversed(range(depth))])
        self.upconvs = nn.ModuleList([conv_block(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(chs[0], cout, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        h = skips.pop()
        for up, uc in zip(self.ups, self.upconvs):
            h = uc(torch.cat([up(h), skips.pop()], 1))
        return self.out(h)


# ----------------------------------------------------------------------------- 1) 检测网络
class Detector(nn.Module):
    """
    单 FOV 输入 (B,1,H,W)，输出 dict，每项 (B,1,H,W)：
      logit, p, dx, dy ∈(-0.5,0.5)·1.5 (允许略越界), N (光子), sigma, bg
    加入 CoordConv 通道，便于网络感知位置（边缘分子半截等情况）。
    """
    def __init__(self, base=48, depth=3, photon_scale=1000.0, bg_scale=50.0):
        super().__init__()
        self.net = UNet(1 + 2, 6, base, depth)
        self.photon_scale, self.bg_scale = photon_scale, bg_scale

    def forward(self, x):
        B, _, H, W = x.shape
        o = self.net(torch.cat([x, coord_channels(B, H, W, x.device, x.dtype)], 1))
        logit = o[:, 0:1]
        return dict(
            logit=logit,
            p=torch.sigmoid(logit),
            dx=0.75 * torch.tanh(o[:, 1:2]),
            dy=0.75 * torch.tanh(o[:, 2:3]),
            N=F.softplus(o[:, 3:4]) * self.photon_scale,
            sigma=0.5 + 2.5 * torch.sigmoid(o[:, 4:5]),
            bg=F.softplus(o[:, 5:6]) * self.bg_scale,
        )


# ----------------------------------------------------------------------------- 2) 可微密度图
def soft_density(p, dx, dy, s=0.7, R=3):
    """
    D(x) = Σ_pixels p_ij · G(x - (j+dx_ij, i+dy_ij); s)，高斯截断半径 R。
    用 (2R+1)^2 次平移累加实现，O(HW) 显存，无需 HW×HW 矩阵。
    """
    B, C, H, W = p.shape
    out = p.new_zeros(B, C, H + 2 * R, W + 2 * R)
    us = torch.arange(-R, R + 1, device=p.device, dtype=p.dtype)
    gx = torch.exp(-(us.view(1, -1, 1, 1) - dx) ** 2 / (2 * s * s))   # (B,2R+1,H,W) (C=1)
    gy = torch.exp(-(us.view(1, -1, 1, 1) - dy) ** 2 / (2 * s * s))
    for a in range(2 * R + 1):          # y 方向
        py = p * gy[:, a:a + 1]
        for b in range(2 * R + 1):      # x 方向
            out[:, :, a:a + H, b:b + W] += py * gx[:, b:b + 1]
    return out[:, :, R:R + H, R:R + W]


# ----------------------------------------------------------------------------- 3) 配准网络
def cross_correlation(a, b):
    """
    FFT 全局互相关 (B,1,H,W)，零位移在图像中心。峰的位置 = 平移量，
    让网络只需“读出峰的位置”，而不是从头学会匹配；对低密度（少量分子）尤其关键。
    """
    a = a - a.mean((-2, -1), keepdim=True)
    b = b - b.mean((-2, -1), keepdim=True)
    H, W = a.shape[-2:]
    c = torch.fft.irfft2(torch.fft.rfft2(a) * torch.conj(torch.fft.rfft2(b)), s=(H, W))
    c = torch.roll(c, shifts=(H // 2, W // 2), dims=(-2, -1))
    c = c / (a.flatten(1).norm(dim=1) * b.flatten(1).norm(dim=1) + 1e-6)[:, None, None, None]
    return c * 10.0


def soft_argmax_shift(corr, beta, search_r, win=3):
    """
    只在物理允许的平移范围 |shift| ≤ search_r 内找互相关峰，再在峰附近 (2win+1)^2
    窗口内做 soft-argmax，得到亚像素平移 (B,2)，可微。另返回峰高 (B,) 作为置信度。
    corr 零位移在 (H//2, W//2)。
    """
    B, _, H, W = corr.shape
    ys = (torch.arange(H, device=corr.device) - H // 2).abs()
    xs = (torch.arange(W, device=corr.device) - W // 2).abs()
    inside = (ys[:, None] <= search_r) & (xs[None, :] <= search_r)
    corr = corr.masked_fill(~inside, -1e4)
    flat = corr.flatten(1)
    peak = flat.max(1).values
    idx = flat.argmax(1)
    py, px = idx // W, idx % W
    us = torch.arange(-win, win + 1, device=corr.device)
    yy = (py[:, None] + us[None]).clamp(0, H - 1)                 # (B,n)
    xx = (px[:, None] + us[None]).clamp(0, W - 1)
    patch = corr[torch.arange(B)[:, None, None], 0, yy[:, :, None], xx[:, None, :]]  # (B,n,n)
    w = torch.softmax(beta * patch.flatten(1), 1).reshape_as(patch)
    sy = (w.sum(2) * yy.to(corr.dtype)).sum(1) - H // 2
    sx = (w.sum(1) * xx.to(corr.dtype)).sum(1) - W // 2
    return torch.stack([sx, sy], 1), peak


class RegEncoder(nn.Module):
    def __init__(self, cin, H, W, base=32):
        super().__init__()
        layers, c = [], cin
        chs = [base, base * 2, base * 4, base * 8]
        for co in chs:  # 每层下采样 2 倍：64 -> 4
            layers += [nn.Conv2d(c, co, 3, stride=2, padding=1), nn.GroupNorm(8, co), nn.ELU(inplace=True),
                       nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.ELU(inplace=True)]
            c = co
        self.conv = nn.Sequential(*layers)
        h, w = H // 16, W // 16
        # 保留空间排布(flatten)，不用全局池化：缩放/旋转需要知道“哪里偏了多少”
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c * h * w, 256), nn.ELU(inplace=True),
                                nn.Linear(256, 5))
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)  # 初始输出恒等变换

    def forward(self, x):
        return self.fc(self.conv(x))


class RegNet(nn.Module):
    """
    级联残差配准。每一级输入：[warp(moving), fixed, |差|, coords]，输出 δ 的 5 参数
    (按物理范围缩放)；组合 T ← T ∘ δ。每一级权重独立（第一级负责粗配准，后面负责细化）。
    """
    def __init__(self, cin_per_fov, H, W, sim_cfg, n_cascade=3, base=32):
        super().__init__()
        self.n_cascade = n_cascade
        self.H, self.W = H, W
        cin = 3 * cin_per_fov + 2 + 1      # +1: 互相关图
        self.stages = nn.ModuleList([RegEncoder(cin, H, W, base) for _ in range(n_cascade)])
        rng = torch.tensor([sim_cfg.max_shift, sim_cfg.max_shift, sim_cfg.max_scale_dev,
                            sim_cfg.max_scale_dev, math.radians(sim_cfg.max_rot_deg)])
        self.register_buffer("rng", rng)
        self.beta = nn.Parameter(torch.full((n_cascade,), math.log(2.0)))  # soft-argmax 温度（可学）
        self.gate_k = nn.Parameter(torch.full((n_cascade,), 3.0))
        self.gate_b = nn.Parameter(torch.full((n_cascade,), 1.0))

    def forward(self, moving, fixed):
        B = moving.shape[0]
        M = params_to_matrix(identity_params(B, moving.device, moving.dtype))
        coords = coord_channels(B, self.H, self.W, moving.device, moving.dtype)
        Ms = []
        for i, stage in enumerate(self.stages):
            warped = warp_to_reference(moving, M)
            corr = cross_correlation(warped[:, :1], fixed[:, :1])
            x = torch.cat([warped, fixed, (warped - fixed).abs(), corr, coords], 1)
            d = torch.tanh(stage(x)) * self.rng / (2.0 ** i) * 1.5   # 后面各级残差范围逐渐缩小
            # 平移 = 互相关峰的 soft-argmax（显式、亚像素） + 网络残差
            # 低密度/某 FOV 几乎没分子时互相关峰不可靠 -> 可学习门控，峰低时退化为纯 CNN
            r = int(math.ceil(float(self.rng[0]) * 1.5 / 2 ** i)) + 1
            t_corr, peak = soft_argmax_shift(corr, self.beta.exp()[i], r)
            g = torch.sigmoid(self.gate_k[i] * (peak - self.gate_b[i]))[:, None]
            d = d + torch.cat([g * t_corr, d.new_tensor([1.0, 1.0, 0.0]).expand(B, 3)], 1)
            M = M @ params_to_matrix(d)
            Ms.append(M)
        return Ms  # 每一级的累计变换（深监督用），最后一项为最终结果


# ----------------------------------------------------------------------------- 4) 整体模型
class ThreeFOVRegistration(nn.Module):
    """
    reg_input = "maps": 三图 -> Detector -> 密度图 -> RegNet  （推荐，两阶段）
    reg_input = "raw" : 三图 -> RegNet（端到端对照，不经过检测）
    """
    def __init__(self, sim_cfg, reg_input="maps", n_cascade=3, det_base=48, reg_base=32):
        super().__init__()
        self.cfg = sim_cfg
        self.reg_input = reg_input
        H = W = sim_cfg.img_size
        self.detector = Detector(base=det_base)
        cin = 2 if reg_input == "maps" else 1   # maps: [密度, 归一化图像]; raw: [图像]
        self.regnet = RegNet(cin, H, W, sim_cfg, n_cascade, reg_base)

    def detect(self, img):
        """img (B,K,H,W) -> dict, 每项 (B,K,H,W)"""
        B, K, H, W = img.shape
        out = self.detector(img.reshape(B * K, 1, H, W))
        return {k: v.reshape(B, K, H, W) for k, v in out.items()}

    def reg_features(self, img, det=None):
        B, K, H, W = img.shape
        x = img / (img.flatten(2).std(-1)[..., None, None] + 1e-6)   # 对比度归一，抑制背景差异
        x = x - x.flatten(2).mean(-1)[..., None, None]
        if self.reg_input == "raw":
            return x[:, :, None]                                    # (B,K,1,H,W)
        dens = soft_density(det["p"].reshape(B * K, 1, H, W), det["dx"].reshape(B * K, 1, H, W),
                            det["dy"].reshape(B * K, 1, H, W)).reshape(B, K, H, W)
        return torch.stack([dens, 0.25 * x], 2)                     # (B,K,2,H,W)

    def forward(self, img):
        ref = self.cfg.ref_index
        det = self.detect(img) if self.reg_input == "maps" else None
        feats = self.reg_features(img, det)
        others = [k for k in range(img.shape[1]) if k != ref]
        Ms = {k: self.regnet(feats[:, k], feats[:, ref]) for k in others}
        params = torch.stack([matrix_to_params(Ms[k][-1]) for k in others], 1)  # (B,2,5)
        return dict(det=det, Ms=Ms, params=params)
