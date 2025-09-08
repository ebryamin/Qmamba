@dataclass
class Args:
    d_model=d_model
    expand=4
    dt_rank=d_model//16
    d_conv=3
    conv_bias=True
    bias=False
    d_inner=d_model*expand
    
    
    
    d_state=16,
    d_conv=4,
    expand=2,
    #dt_rank="auto",
    dt_min=0.001,
    dt_max=0.1,
    dt_init="random",
    dt_scale=1.0,
    dt_init_floor=1e-4,
    conv_bias=True,
    bias=False,
    use_fast_path=False,  
    layer_idx=None,
    device=None,
    dtype=None,
    
    Selection_method='HQC'
    
    
    ###################### the modules 
    
    sum([p.numel() for p in model.parameters()])