# Copyright (c) 2023, Tri Dao, Albert Gu.

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from einops import rearrange, repeat
model_name='QMLC'
from model.mamba.utils.selective_scan_interface import selective_scan_fn
if model_name in ['QMLC']:
    from model.Quantum.Q_model import Model
    from model.Quantum.utils.Qops import suggest_qubits
#'''
try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_fn, causal_conv1d_update = None, None

try:
    from Qmamba.model.mamba.utils.selective_state_update import selective_state_update
except ImportError:
    selective_state_update = None


RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None
    
#'''
#causal_conv1d_fn=None
class Mamba(nn.Module):
    def __init__(self,d_model,configs,layer_idx=None):
        #factory_kwargs = {"device": configs.device, "dtype": configs.dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = configs.d_state
        self.d_conv = configs.d_conv
        self.d_inner = configs.d_inner
        self.dt_rank = configs.dt_conf['dt_rank']
        self.selection_method=configs.selection_method
        self.use_fast_path = None
        self.layer_idx = layer_idx

        if self.selection_method == 'HQC':
            self.in_proj = Model(configs,'in_proj')
            #self.x_proj=Model(configs,flag='x_proj')
            self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False,**configs.kwargs )
            #self.dt_proj=Model(configs,flag='dt_proj')
            
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **configs.kwargs)
            #self.out_proj=Model(configs,flag='out_proj')
            self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=configs.bias, **configs.kwargs)
            
        else:
            self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False,**configs.kwargs )
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **configs.kwargs)
            self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=configs.bias, **configs.kwargs)
            self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=configs.bias, **configs.kwargs)


        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=configs.conv_bias,
            kernel_size=configs.d_conv,
            groups=self.d_inner,
            padding=configs.d_conv - 1,
            **configs.kwargs,
        )

        self.activation = "silu"
        self.act = nn.SiLU()


        # S4D real initialization
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=configs.kwargs['device']),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.d_inner, device=configs.kwargs['device']))  # Keep in fp32
        self.D._no_weight_decay = True


        dt_init_std = configs.dt_conf['dt_rank']**-0.5 * configs.dt_conf['dt_scale']
        if configs.dt_conf['dt_init']=='constant':
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif configs.dt_conf['dt_init']=="random":
            nn.init.uniform_(self.dt_proj.weight,-dt_init_std,dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(self.d_inner, **configs.kwargs) * (math.log(configs.dt_conf['dt_max']) - math.log(configs.dt_conf['dt_min']))
            + math.log(configs.dt_conf['dt_min'])
        ).clamp(min=configs.dt_conf['dt_init_floor'])
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)                              
        self.dt_proj.bias._no_reinit = True





        
    def forward(self, hidden_states, inference_params=None):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        batch, seqlen, dim = hidden_states.shape

        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(hidden_states, conv_state, ssm_state)
                return out

        # We do matmul and transpose BLH -> HBL at the same time
        if self.selection_method =='HQC':
            xz=self.in_proj(hidden_states)
            #print(f'xz (projected hidden state: in_proj) shape is: \n {xz.shape}')
        else:
            xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen)
            if self.in_proj.bias is not None:
                xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        # In the backward pass we write dx and dz next to each other to avoid torch.cat
        #print(f'inference param is:\n {inference_params}\n causal conv 1d is:\n {causal_conv1d_fn}\n and self.use fast path is:\n{self.use_fast_path} ')
        if self.use_fast_path  is not None and inference_params is None:  # Doesn't support outputting the states
            raise 'for now we dont use fast path'
        else:
            x, z = xz.chunk(2, dim=1)
            #print(f'the x anself.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **configs.kwargs)d z shape is \n{x.shape}\n {z.shape},')
            # Compute short convolution
            if conv_state is not None:
                # If we just take x[:, :, -self.d_conv :], it will error if seqlen < self.d_conv
                # Instead F.pad will pad with zeros if seqlen < self.d_conv, and truncate otherwise.
                conv_state.copy_(F.pad(x, (self.d_conv - x.shape[-1], 0)))  # Update state (B D W)
            if causal_conv1d_fn is None:
                x = self.act(self.conv1d(x)[..., :seqlen])
            else:
                assert self.activation in ["silu", "swish"]
                
                x = causal_conv1d_fn(
                    x=x,
                    weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                )
                

            # We're careful here about the layout, to avoid extra transposes.
            # We want dt to have d as the slowest moving dimension
            # and L as the fastest moving dimension, since those are what the ssm_scan kernel expects.
            #print(f'X before x_dbl sahpe is: {x.shape}')
            if self.selection_method=='HQC':
                #x_dbl=self.x_proj(x)
                x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
                dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
                
                #B.contiguous()
                #C.contiguous()
                #print(f'the x_dbl (x_proj) is \n: {x_dbl.shape} dt befor dt_proj is:\n{dt.shape}\n b is:\n{B.shape}\n and C is:\n {C.shape}')
                #dt=rearrange(dt,"b d l -> (b l) d")
                dt = self.dt_proj.weight @ dt.t()
                dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
                #dt.contiguous()
                #dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
                B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
                C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
                
                #y=x
                
                assert self.activation in ["silu", "swish"]
                y = selective_scan_fn(
                    x,
                    dt,
                    A,
                    B,
                    C,
                    self.D.float(),
                    z=z,
                    delta_bias=None,
                    delta_softplus=True,
                    return_last_state=ssm_state is not None,
                )
                #print('passed trough selective scan')
                
            else:
                x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))  # (bl d)
                #print(f'x_dbl is:\n {x_dbl.shape}')
                #print(f'dt_rank {self.dt_rank} and d_state {self.d_state}')
                dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)

                dt = self.dt_proj.weight @ dt.t()
                dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
                B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
                C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
                assert self.activation in ["silu", "swish"]
            
                y = selective_scan_fn(
                    x,
                    dt,
                    A,
                    B,
                    C,
                    self.D.float(),
                    z=z,
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                    return_last_state=ssm_state is not None,
                )
            
            #y=x
            if ssm_state is not None:
                y, last_state = y
                ssm_state.copy_(last_state)
            
            if self.selection_method =='HQC':
                #out=self.out_proj(y)
                y = rearrange(y, "b d l -> b l d")
                out = self.out_proj(y)
            else:
                y = rearrange(y, "b d l -> b l d")
                out = self.out_proj(y)
                #print(f'the output is:\n {out.shape}')
        return out