import math
from dataclasses import dataclass
from typing import Union
import sys
#sys.path.append("/content/drive/MyDrive/testModel/Qmamba")

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.mamba.mamba_simple import Mamba as Mamba_core
#from config.cfg import mamba_configs


class Mamba_mixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config=config

        self.layers = nn.ModuleList([ResidualBlock(config=config,index_identifier=i) for i in range(config.mamba_n_layers)])

    def forward(self, x):
        # x : (B, L, D)

        # y : (B, L, D)

        for layer in self.layers:
            x = layer(x)

        return x


class ResidualBlock(nn.Module):
    def __init__(self, config,index_identifier):
        super().__init__()

        self.mixer = Mamba_core(config.d_model,config,layer_idx=index_identifier)
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps, config.mup)

    def forward(self, x):
        # x : (B, L, D)

        # output : (B, L, D)

        output = self.norm(self.mixer(self.norm(x)) + x)
        return output



class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, use_mup: bool = False):
        super().__init__()

        self.use_mup = use_mup
        self.eps = eps

        # https://arxiv.org/abs/2404.05728, RMSNorm gains prevents muTransfer (section 4.2.3)
        if not use_mup:
            self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        if not self.use_mup:
            return output * self.weight
        else:
            return output

