import json
from dataclasses import dataclass , field , asdict
import copy
import math


# this is main mamba config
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
    pad_vocab_size_multiple:int = 8
    tie_embeddings: bool = True

    def to_json_string(self):
        return json.dumps(asdict(self))

    def to_dict(self):
        return asdict(self)
    
ssm_cfg = copy.deepcopy(MambaConfig.ssm_cfg)
ssm_layer = MambaConfig.ssm_cfg.pop("layer", "Mamba1")





# this is the AlexTL config


'''
@dataclass
class MambaConfig:
    d_model: int # D
    n_layers: int
    dt_rank: Union[int, str] = 'auto'
    d_state: int = 16 # N in paper/comments
    expand_factor: int = 2 # E in paper/comments
    d_conv: int = 4

    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random" # "random" or "constant"
    dt_scale: float = 1.0
    dt_init_floor = 1e-4

    rms_norm_eps: float = 1e-5
    base_std: float = 0.02

    bias: bool = False
    conv_bias: bool = True
    inner_layernorms: bool = False # apply layernorms to internal activations

    mup: bool = False
    mup_base_width: float = 128 # width=d_model

    pscan: bool = True # use parallel scan mode or sequential mode when training
    use_cuda: bool = False # use official CUDA implementation when training (not compatible with (b)float16)

    def __post_init__(self):
        self.d_inner = self.expand_factor * self.d_model # E*D = ED in comments

        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

        # muP
        if self.mup:
            self.mup_width_mult = self.d_model / self.mup_base_width
            '''
            
            
            
            
@dataclass
class MambaConfig:


    def __post_init__(self):
        self.d_inner = self.expand_factor * self.d_model # E*D = ED in comments

        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

        # muP
        if self.mup:
            self.mup_width_mult = self.d_model / self.mup_base_width

# this is my config QM_simple.ipynb

@dataclass
class mamba_configs:
    model_name='QMLC'
    selection_method='HQC'

############## Mamba ##########
#_________ H param __________
    d_model=d_model
    mamba_n_layers=1
    lr={'in_projs':1e-4,'x_projs':1e-5,'dt_projs':1e-6,'out_projs':3e-5,'others':1e-3}
    expand=4
    d_inner=math.ceil(d_model*expand)
    d_state=16
    bias=False
    d_conv=4
    conv_bias=True
    
    
    inner_layernorms: bool = False # apply layernorms to internal activations
    rms_norm_eps: float = 1e-5
    base_std: float = 0.02
    mup: bool = False
    mup_base_width: float = 128 # width=d_model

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
    Q_num_layers=1
    input_transform=None
    proj={
        'in_proj': (d_model,2*d_inner),
        'x_proj': (d_inner,dt_rank + d_state*2),
        'dt_proj': (dt_rank,d_inner),
        'out_proj':(d_inner,d_model)
    }
    
    
    
label = np.argmax(logits.cpu().numpy())