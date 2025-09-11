import os
import sys
import math

#Add your custom python_lib
sys.path.append("/content/drive/MyDrive/python_libs")

# Point to Colab's CUDA libs
os.environ["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")


import os
import sys
# Add the parent directory (Qmamba) to the system path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.mamba.mamba_simple import Mamba
from model.utils.expand import expand_rates
import torch 
from dataclasses import dataclass

from model.Quantum.utils import Qops



d_model=256
input = torch.randn(32,784,d_model).to('cuda')
B,L,D=input.shape

scale_dic=expand_rates(64,100)


@dataclass
class configs:
    model_name='QMLC'
    selection_method='HQC'

############## Mamba ##########
#_________ H param __________
    d_model=d_model
    expand=4
    d_inner=math.ceil(d_model*expand)
    d_state=23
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
    Q_num_layers=1
    input_transform=None
    proj={
        'in_proj': (d_model,2*d_inner),
        'x_proj': (d_inner,dt_rank + d_state*2),
        'dt_proj': (dt_rank,d_inner),
        'out_proj':(d_inner,d_model)   
    }

model=Mamba(d_model,configs,layer_idx=None).to('cuda')
out=model(input)
