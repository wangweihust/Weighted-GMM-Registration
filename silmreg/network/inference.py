# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""
Loading the two trained networks and estimating the transforms from simulated images.

single-frame network : one estimate per frame (FOV1->FOV2, FOV3->FOV2), median over frames.
200-frame network    : one estimate per group of frames (trained with 200 frames).
Input: photon images (negative values clipped to 0) divided by cfg.sim.input_scale.
Output: 2 x 3 affine matrices (reference -> moving) in absolute pixel coordinates.
"""
from __future__ import annotations

import numpy as np
import torch

from .config import TrainConfig
from .models import ThreeFOVRegistration
from .multiframe import MultiFrameRegistration
from .transforms import params_to_matrix

SIZE = 128


def load_network(path, joint, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = TrainConfig.from_dict(ck['cfg']); cfg.device = device
    if cfg.sim.img_size != SIZE or cfg.reg_input != 'maps':
        raise ValueError('Only the supplied 128x128 "maps" checkpoints are supported')
    if joint and ck.get('group_frames') != 200:
        raise ValueError('The joint checkpoint must be trained with group_frames=200')
    if joint:
        m = MultiFrameRegistration.from_train_config(cfg)
    else:
        m = ThreeFOVRegistration(cfg.sim, cfg.reg_input, cfg.n_cascade, det_base=cfg.det_base, reg_base=cfg.reg_base)
    m = m.to(device).eval()
    m.load_state_dict(ck['model']); m.requires_grad_(False)
    return m, cfg


def centred_to_absolute(params, size=SIZE):
    """Network parameters (tx, ty, sx, sy, theta; about the centre) -> 2 x 3 absolute matrices.
    sx and sy are replaced by their mean (similarity transform)."""
    p = np.asarray(params, np.float32).copy(); p[..., 2:4] = p[..., 2:4].mean(-1, keepdims=True)
    A = params_to_matrix(torch.from_numpy(p)).numpy()[..., :2, :]; c = np.full(2, (size - 1) / 2)
    A[..., 2] += c - np.einsum('...ij,j->...i', A[..., :2], c)
    return A.astype(np.float64)


def photons(a):
    return np.maximum(np.asarray(a, np.float32), 0)


class NetworkRegistration:
    def __init__(self, weights_dir, device='cuda', chunk=16, which=('network', 'network200')):
        if str(device).startswith('cuda') and not torch.cuda.is_available():
            device = 'cpu'
        self.device, self.chunk = device, chunk
        self.models, self.cfgs = {}, {}
        files = {'network': 'single_frame.pt', 'network200': 'joint200.pt'}
        for name in which:
            self.models[name], self.cfgs[name] = load_network(str(weights_dir / files[name]), name == 'network200', device)

    @torch.inference_mode()
    def estimate(self, name, stacks):
        """stacks (3, F, 128, 128). Returns {0: A1, 2: A3}."""
        F = stacks.shape[1]
        batch = [stacks[k] for k in range(3)]
        model, cfg = self.models[name], self.cfgs[name]
        if name == 'network':
            prm = []
            for a in range(0, F, self.chunk):
                x = torch.as_tensor(photons(np.stack([s[a:a + self.chunk] for s in batch], 1)),
                                    device=self.device) / cfg.sim.input_scale
                prm.append(model(x)['params'].cpu().numpy())
            arr = centred_to_absolute(np.concatenate(prm))
            est = {k: np.median(arr[:, j], axis=0) for j, k in enumerate((0, 2))}
        else:
            x = torch.as_tensor(photons(np.stack(batch, 1)), device=self.device)[None] / cfg.sim.input_scale
            f = model.encode_frames(x, chunk=self.chunk)
            arr = centred_to_absolute(model.forward_features(f, chunk=self.chunk)['params'][0].cpu().numpy())
            est = {k: arr[j] for j, k in enumerate((0, 2))}
        if str(self.device).startswith('cuda'):
            torch.cuda.synchronize()
        return est
