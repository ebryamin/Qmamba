from functools import partial 
import sys ,os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.mamba.mamba_simple import Mamba
from dataclasses import dataclass
import math 


d_model=64
layer_idx=1
B,L=16,1

@dataclass
class configs:
    model_name='QMLC'
    selection_method='HQC'

############## Mamba ##########
#_________ H param __________
    d_model=d_model
    expand=0.01
    d_inner=math.ceil(d_model*expand)
    d_state=8
    bias=False
    d_conv=4
    conv_bias=True
    
#_________ rank initialization __________
    dt_rank=d_model//16
    dt_conf={
        'dt_init':"random",
        'dt_rank': dt_rank,
        'dt_scale':1.0,
        'dt_max':0.1,
        'dt_min':0.001,
        'dt_init_floor':1e-4}
    
#_________ internal Mamba params __________
    use_fast_path=None,  
    layer_idx=None,
    
    kwargs={
        'device':None,
        'dtype':None}

#_________ Quantum configs __________
    QML_device='default.qubit'
    Q_num_layers=2
    batch_len=B*L
    input_transform=None
    proj={
        'in_proj': [d_model,2*d_inner],
        'x_proj': [d_inner,dt_rank + d_state*2],
        'dt_proj': [dt_rank,d_inner],
        'out_proj':[d_inner,d_model]   
    }
    
    def to_ssm_cfg(self):
        return {
            "d_state": self.d_state,
            "bias": self.bias,
            "d_conv": self.d_conv,
            "conv_bias": self.conv_bias,
            "dt_rank": self.dt_rank,
            **self.dt_conf,
            "use_fast_path": self.use_fast_path,
            "layer_idx": self.layer_idx,
            **self.kwargs,
        }
    
    

from dataclasses import dataclass, field


@dataclass
class MambaConfig:

    d_model: int = 2560
    d_intermediate: int = 0
    n_layer: int = 64
    vocab_size: int = 50277
    ssm_cfg: dict = field(default_factory=dict)
    attn_layer_idx: list = field(default_factory=list)
    attn_cfg: dict = field(default_factory=dict)
    rms_norm: bool = True
    residual_in_fp32: bool = True
    fused_add_norm: bool = True
    pad_vocab_size_multiple: int = 8
    tie_embeddings: bool = True
    
cfg=MambaConfig()
conf=configs()
cfg.ssm_cfg = conf.to_ssm_cfg()
print(cfg.ssm_cfg)
'''
mixer_cls = partial(
            Mamba,
            layer_idx=layer_idx,
            configs=cfg.ssm_cfg#,
            #**factory_kwargs
        )
#xix=mixer_cls(12)
#print(xix)
'''
