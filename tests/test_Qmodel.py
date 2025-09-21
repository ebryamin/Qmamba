from dataclasses import dataclass 
import torch
import os
import sys
# Add the parent directory (Qmamba) to the system path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.Quantum.utils.Qops import suggest_qubits
from model.Quantum.Q_model import Model
import math
import numpy as np

'''
for testing in_proj: (B,L,D)->(B,D,L) so  the input must be (*,*,d_model)
for testing x_proj: (B,D,L)-> (B,D,L) so the input must be (*,d_inner,*)
for testing dt_proj: (B,D,L)-> (B,D,L) so the input must be (*,dt_rank,*)
for testing out_proj: (B,D,L)-> (B,L,D) so the input must be (*,d_inner,*)
'''
input=torch.randn(16,784,64)
B, L,D  = input.shape
#total_elements = B * L * D
#num_qubits = int(torch.ceil(torch.log2(torch.tensor(float(total_elements)))).item())
num_qubits=suggest_qubits(input)
@dataclass
class configs:
    QML_device='default.qubit'
    init_quantum_interval=np.pi/8
    Q_num_layers=1
    model_name='RYRA'
    d_model=64
    d_inner=128
    dt_rank=13
    d_state=23
    input_transform=None
    proj={
        'in_proj': (d_model,2*d_inner),
        'x_proj': (d_inner,dt_rank+d_state*2),
        'dt_proj': (dt_rank,d_inner),
        'out_proj':(d_inner,d_model)   
    }
    
    kwargs={
        'device':None,
        'dtype':None}
flag='in_proj'
    
model=Model(configs,flag)
out=model(input)
#print(f'the number of Qubits is {num_qubits}')
print(f'input with shape:\n{input.shape}')
print(f'output: with shape\n {out.shape}')
print(f'the number of params: {sum([p.numel() for p in model.parameters()])}')
#for name, param in model.named_parameters():
#    print(name, param.shape)
#print(model.model.out_map.weight)
#print(model.model.quantum_layer.weights)
