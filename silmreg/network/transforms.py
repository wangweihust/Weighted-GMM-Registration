# Authors: Hangfeng, Wei
"""
配准参数 <-> 仿射矩阵 的工具函数（全部可微，支持 batch）。

约定（非常重要）：
    以 FOV2 为参考系。参数 T_k = (tx, ty, sx, sy, theta) 描述
        x_k = R(theta) @ diag(sx, sy) @ (x_2 - c) + c + t
    即：FOV2 中位于 x_2 的分子，在 FOV_k 中出现在 x_k。
    c 为图像中心 ((W-1)/2, (H-1)/2)，像素中心位于整数坐标。

    这样定义的好处：把 FOV_k 重采样到 FOV2 网格时，对 FOV2 的每个像素 x_2
    只需到 FOV_k 的 T_k(x_2) 处取值 —— 正好是 grid_sample 需要的映射，
    所以“预测的参数”可以直接用来把 FOV1/FOV3 配到 FOV2 上。
"""
import math
import torch

PARAM_NAMES = ["tx", "ty", "sx", "sy", "theta"]


def params_to_matrix(p: torch.Tensor) -> torch.Tensor:
    """p: (..., 5) -> 3x3 齐次矩阵 (..., 3, 3)，作用在“以中心为原点”的坐标上。"""
    tx, ty, sx, sy, th = p.unbind(-1)
    c, s = torch.cos(th), torch.sin(th)
    zero, one = torch.zeros_like(tx), torch.ones_like(tx)
    rows = [
        torch.stack([c * sx, -s * sy, tx], -1),
        torch.stack([s * sx, c * sy, ty], -1),
        torch.stack([zero, zero, one], -1),
    ]
    return torch.stack(rows, -2)


def matrix_to_params(M: torch.Tensor) -> torch.Tensor:
    """3x3 -> 5 参数。对级联组合后可能出现的极小剪切做最近投影（忽略剪切）。"""
    a00, a10 = M[..., 0, 0], M[..., 1, 0]
    a01, a11 = M[..., 0, 1], M[..., 1, 1]
    th = torch.atan2(a10, a00)
    sx = torch.sqrt(a00 ** 2 + a10 ** 2)
    c, s = torch.cos(th), torch.sin(th)
    sy = -s * a01 + c * a11
    return torch.stack([M[..., 0, 2], M[..., 1, 2], sx, sy, th], -1)


def apply_matrix(M: torch.Tensor, xy: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """M: (B,3,3); xy: (B,N,2) 像素坐标; center: (2,) -> (B,N,2)"""
    q = xy - center
    out = torch.einsum("bij,bnj->bni", M[:, :2, :2], q) + M[:, None, :2, 2]
    return out + center


def identity_params(B, device=None, dtype=torch.float32):
    p = torch.zeros(B, 5, device=device, dtype=dtype)
    p[:, 2:4] = 1.0
    return p


def sample_params(B, cfg, device=None):
    """按配置范围均匀采样真值配准参数。"""
    u = lambda: (torch.rand(B, device=device) * 2 - 1)
    tx = u() * cfg.max_shift
    ty = u() * cfg.max_shift
    sx = 1 + u() * cfg.max_scale_dev
    sy = 1 + u() * cfg.max_scale_dev
    th = u() * math.radians(cfg.max_rot_deg)
    return torch.stack([tx, ty, sx, sy, th], -1)


def warp_to_reference(img: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """
    把 FOV_k 的图像/特征图 (B,C,H,W) 重采样到 FOV2 网格。
    M 为 FOV2->FOV_k 的矩阵（即本模块约定的 T_k）。可微。
    """
    B, C, H, W = img.shape
    dev, dt = img.device, img.dtype
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=dt),
                            torch.arange(W, device=dev, dtype=dt), indexing="ij")
    grid = torch.stack([xs, ys], -1).reshape(1, -1, 2).expand(B, -1, -1)
    center = torch.tensor([(W - 1) / 2, (H - 1) / 2], device=dev, dtype=dt)
    src = apply_matrix(M, grid, center)                      # FOV_k 中的像素坐标
    gx = src[..., 0] / (W - 1) * 2 - 1                       # align_corners=True
    gy = src[..., 1] / (H - 1) * 2 - 1
    g = torch.stack([gx, gy], -1).reshape(B, H, W, 2)
    return torch.nn.functional.grid_sample(img, g, mode="bilinear",
                                           padding_mode="zeros", align_corners=True)


def displacement_error(M_pred, M_gt, H, W, n=8):
    """
    在 FOV 内取 n×n 网格点，比较预测/真值变换后的位置，返回平均位移误差 (B,) 单位像素。
    这是单位统一的配准损失：平移、缩放、旋转的误差都换算成“像素位移”。
    """
    dev, dt = M_pred.device, M_pred.dtype
    ys, xs = torch.meshgrid(torch.linspace(0, H - 1, n, device=dev, dtype=dt),
                            torch.linspace(0, W - 1, n, device=dev, dtype=dt), indexing="ij")
    pts = torch.stack([xs, ys], -1).reshape(1, -1, 2).expand(M_pred.shape[0], -1, -1)
    c = torch.tensor([(W - 1) / 2, (H - 1) / 2], device=dev, dtype=dt)
    d = apply_matrix(M_pred, pts, c) - apply_matrix(M_gt, pts, c)
    return d.norm(dim=-1).mean(-1)
