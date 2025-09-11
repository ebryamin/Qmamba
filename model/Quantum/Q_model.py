import torch
import torch.nn as nn
import torch.nn.functional as F
# import numpy as np
from model.Quantum.utils.Qops import *
import pennylane as qml
from pennylane import numpy as np
from model.Quantum.QMLC import QMLC
#TODO prijfer



class Model(nn.Module):
    """
    Just one Linear layer
    """
    def __init__(self,configs,flag):
        super(Model, self).__init__()
        
        
    
        self.QML_device = configs.QML_device
        self.num_layers = configs.Q_num_layers
        self.dt_conf=None
        
        self.flag=flag
        '''
        if self.flag=='in_proj':
            self.num_qubits = suggest_qubits(configs.proj['in_proj'][0])
            self.out_Transform=configs.proj['in_proj'][1]
        if self.flag=='x_proj':
            self.num_qubits = suggest_qubits(configs.proj['x_proj'][0])
            self.out_Transform=configs.proj['x_proj'][1]
        if self.flag =='dt_proj':
            self.num_qubits = suggest_qubits(configs.proj['dt_proj'][0])
            self.out_Transform=configs.proj['dt_proj'][1]
            self.dt_conf=configs.dt_conf
        if self.flag == 'out_proj':
            self.num_qubits = suggest_qubits(configs.proj['out_proj'][0])
            self.out_Transform=configs.proj['out_proj'][1]
        '''
        
        self.num_qubits,self.out_Transform=assign_dim(flag,configs.proj)
            
        print(f'the number of qubit is: {self.num_qubits}')
        self.input_transform=configs.input_transform
        self.model_name=configs.model_name
        self.kwargs=configs.kwargs
        if self.model_name=='QMLC':
            self.model = QMLC(self.input_transform,self.out_Transform,self.num_qubits,self.QML_device, self.num_layers,self.dt_conf,self.kwargs)
        
    def forward(self, x):
        if self.flag in ['x_proj','dt_proj']:
            x = self.model(x.permute(0,2,1)).permute(0,2,1) #BDL -> BDL
            print(f'Tensor shape is: \n {x.shape}')
        elif self.flag == 'in_proj':
            x = self.model(x).permute(0,2,1) #BLD -> BDL
            print(f'Tensor shape is: \n {x.shape}')
        elif self.flag=='out_proj':
            x = self.model(x.permute(0,2,1)).permute(0,1,2)#BDL -> BLD
            print(f'Tensor shape is: \n {x.shape}')
        return x
    

'''
model1(simple): input -> with exponential Quantum amlitude compression output: number of qubit
expansion of d_model to d_inner could be exponentially large exp >~ 4 
    example x(1,1024,1)-> VQC -> out(1,10,1) -> expanding:4 -> out(1,40,1)
needed to increase expressivity and hidden layers 

model2(out shaping): output shaping is gonna modify it by affine transformation to meet the large this version is better to use lower expanding rate
    example x(1,1024,1) -> VQC -> (1,10,1) -> Tr{.} -> out(1,1024,1) -> expanding: 2 -> out(1,2048,1)
    
model3 (Classical non linear layer): this model is gonna be initialized to be as a base line for fair comparision using sequential MLPs to increase complexity
===================
we have 4 gates for selection mechanism
1. in_proj (d_model,2*d_inner)
2. x_proj(d_inner,dt_rank+2*d_state)
3. dt_proj (dt_rank,d_inner)
4. out_proj (d_inner,d_model) what if the task be classification?
'''


if __name__=='__main__':
    from dataclasses import dataclass 
    input=torch.randn(7,5,3)
    #B, L, D = input.shape
    #total_elements = B * L * D
    #num_qubits = int(torch.ceil(torch.log2(torch.tensor(float(total_elements)))).item())
    num_qubits=suggest_qubits(input)
    @dataclass
    class configs:
        input_dim=1024
        output_dim=10
        QML_device='default.qubit'
        num_layers=2
        input_transform=False
        out_transform=True
        model_name='QMLC'
        dt_conf={
            'dt_init':"random",
            'dt_rank':"auto",
            'dt_scale':1.0,
            'dt_max':0.1,
            'dt_min':0.001,
            'dt_init_floor':1e-4}
        
    model=Model(configs=configs,num_qubit=num_qubits)
    out=model(input)
    print(f'the number of Qubits is {num_qubits}')
    print(f'input \n{input} \nwith shape:\n{input.shape}')
    print(f'output:\n{out} \n with shape\n {out.shape}')
