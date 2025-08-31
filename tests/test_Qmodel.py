from dataclasses import dataclass 
import torch
import os
import sys
# Add the parent directory (Qmamba) to the system path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.Quantum.utils.Qops import suggest_qubits
from model.Quantum.Q_model import Model
import math
input=torch.randn(7,5,3)
B, L,D  = input.shape
#total_elements = B * L * D
#num_qubits = int(torch.ceil(torch.log2(torch.tensor(float(total_elements)))).item())
num_qubits=suggest_qubits(input)
@dataclass
class configs:
    QML_device='default.qubit'
    Q_num_layers=2
    model_name='QMLC'
    batch_len=B*L
    d_model=17
    d_inner=11
    dt_rank=13
    d_state=8
    input_transform=None
    proj={
        'in_proj': [d_model,None],
        'x_proj': [d_inner,dt_rank+d_state*2],
        'dt_proj': [dt_rank,d_inner],
        'out_proj':[d_inner,d_model]   
    }
    
    kwargs={
        'device':None,
        'dtype':None}
    dt_conf={
        'dt_init':"random",
        'dt_rank':dt_rank,
        'dt_scale':1.0,
        'dt_max':0.1,
        'dt_min':0.001,
        'dt_init_floor':1e-4}
flag='x_proj'
    
model=Model(configs,flag)
out=model(input)
#print(f'the number of Qubits is {num_qubits}')
print(f'input \n \nwith shape:\n{input.shape}')
print(f'output:\n \n with shape\n {out.shape}')

for name, param in model.named_parameters():
    print(name, param.shape)
#print(model.model.out_map.weight)
#print(model.model.quantum_layer.weights)
