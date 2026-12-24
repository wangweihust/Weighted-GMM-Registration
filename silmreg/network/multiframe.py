# -*- coding: utf-8 -*-
# Authors: Hangfeng, Wei
"""Joint 200-frame registration network: per-frame evidence is encoded by the CNN and
mean-pooled over the frames BEFORE the regression head (no parameter averaging)."""
import math

import torch

from .models import ThreeFOVRegistration, coord_channels, cross_correlation, soft_argmax_shift
from .transforms import identity_params, params_to_matrix, matrix_to_params, warp_to_reference
class MultiFrameRegistration(ThreeFOVRegistration):
    """Input B,T,3,H,W; shared T per sequence. Pool evidence BEFORE the FC head.

    For each residual stage, each frame is warped by the current GROUP transform.
    Per-frame paired evidence is encoded by the CNN, then temporally mean pooled.
    The FC head and correlation soft-argmax are evaluated once per group. Frame
    labels remain paired; neither raw sums nor all cross-frame point pairs are used.
    Chunking only controls memory and preserves the temporal mean mathematically.
    """
    @classmethod
    def from_train_config(cls,cfg):
        return cls(cfg.sim,cfg.reg_input,cfg.n_cascade,cfg.det_base,cfg.reg_base)

    @torch.no_grad()
    def encode_frames(self,images,chunk=16):
        b,t,k,h,w=images.shape
        flat=images.reshape(b*t,k,h,w)
        features=[]
        for a in range(0,len(flat),chunk):
            x=flat[a:a+chunk]
            features.append(self.reg_features(x,self.detect(x)))
        return torch.cat(features).reshape(b,t,k,2,h,w)

    def register_pair(self,moving,fixed,chunk=16):
        b,t,c,h,w=moving.shape
        M=params_to_matrix(identity_params(b,moving.device,moving.dtype));history=[]
        for i,stage in enumerate(self.regnet.stages):
            latent_sum=None;corr_sum=None
            for start in range(0,t,chunk):
                count=min(chunk,t-start)
                mov=moving[:,start:start+count].reshape(b*count,c,h,w)
                ref=fixed[:,start:start+count].reshape(b*count,c,h,w)
                group_M=M[:,None].expand(b,count,3,3).reshape(b*count,3,3)
                warped=warp_to_reference(mov,group_M)
                corr=cross_correlation(warped[:,:1],ref[:,:1])
                coords=coord_channels(b*count,h,w,mov.device,mov.dtype)
                x=torch.cat([warped,ref,(warped-ref).abs(),corr,coords],1)
                # Keep geometry, correlation and pooled statistics in float32.
                z=stage.conv(x)
                z=z.reshape(b,count,*z.shape[1:]).sum(1)
                cc=corr.reshape(b,count,1,h,w).sum(1)
                latent_sum=z if latent_sum is None else latent_sum+z
                corr_sum=cc if corr_sum is None else corr_sum+cc
            d=torch.tanh(stage.fc(latent_sum/t))*self.regnet.rng/(2.**i)*1.5
            radius=int(math.ceil(float(self.regnet.rng[0])*1.5/2**i))+1
            shift,peak=soft_argmax_shift(corr_sum/t,self.regnet.beta.exp()[i],radius)
            gate=torch.sigmoid(self.regnet.gate_k[i]*(peak-self.regnet.gate_b[i]))[:,None]
            d=d+torch.cat([gate*shift,d.new_tensor([1.,1.,0.]).expand(b,3)],1)
            M=M@params_to_matrix(d);history.append(M)
        return history

    def forward_features(self,features,chunk=16):
        ref=self.cfg.ref_index
        matrices={k:self.register_pair(features[:,:,k],features[:,:,ref],chunk) for k in range(3) if k!=ref}
        params=torch.stack([matrix_to_params(matrices[k][-1]) for k in matrices],1)
        return dict(params=params,Ms=matrices)

    def forward(self,images,chunk=16):
        return self.forward_features(self.encode_frames(images,chunk),chunk)
