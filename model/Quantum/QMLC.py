import torch
import torch.nn as nn
import pennylane as qml
import math

class QMLC(nn.Module):
    def __init__(self, input_Transform,out_transform,num_qubits, QML_device, num_layers,dt_conf,kwargs): 
        super(QMLC, self).__init__() 
        self.dev = qml.device(QML_device, wires = num_qubits)
        self.num_qubits=num_qubits
        @qml.qnode(self.dev, interface = 'torch' , diff_method="best")
        def quantum_function(inputs, weights):
            qml.AmplitudeEmbedding(features=inputs, wires=range(num_qubits), normalize=True,pad_with=True)
            qml.StronglyEntanglingLayers(weights=weights, wires=range(num_qubits))

            return [qml.expval(qml.PauliZ(i)) for i in range(num_qubits)]
        
        
        self._quantum_circuit = quantum_function
        self.input_transform=input_Transform
        self.out_transform=out_transform

        q_weights_shape = {'weights':(num_layers, num_qubits, 3)}
        if self.input_transform is not None:
            self.input_map = torch.nn.Linear(self.input_transform,num_qubits,device=kwargs['device'],dtype=kwargs['dtype']) 
            
        self.quantum_layer = qml.qnn.TorchLayer(self._quantum_circuit, q_weights_shape) 
        
        if self.out_transform is not None:
            self.out_map = torch.nn.Linear(num_qubits, self.out_transform,device=kwargs['device'],dtype=kwargs['dtype'])
            
            if dt_conf is not None:
                dt_init_std = dt_conf['dt_rank']**-0.5 * dt_conf['dt_scale']
                if dt_conf['dt_init']=='constant':
                    nn.init.constant_(self.out_map.weight, dt_init_std)
                elif dt_conf['dt_init']=="random":
                    nn.init.uniform_(self.out_map.weight,-dt_init_std,dt_init_std)
                else:
                    raise NotImplementedError
                dt = torch.exp(torch.rand(self.out_transform,device=kwargs['device']) * (math.log(dt_conf['dt_max']) - math.log(dt_conf['dt_min'])) + math.log(dt_conf['dt_min'])).clamp(min=dt_conf['dt_init_floor'])
                inv_dt = dt + torch.log(-torch.expm1(-dt))
                with torch.no_grad():
                    self.out_map.bias.copy_(inv_dt)                                
                self.out_map.bias._no_reinit = True
            

        
    def draw_circuit(self):
        input_size=2**self.num_qubits
        dummy_inputs=torch.randn(input_size)
        dummy_inputs=dummy_inputs/torch.norm(dummy_inputs)
        dummy_weights=torch.randn(1,self.num_qubits,3)
        qml.draw_mpl(self._quantum_circuit, level='device',style='sketch')(dummy_inputs, dummy_weights)
    
    def forward(self, batch_input):
        
        y = batch_input.reshape(batch_input.shape[0] * batch_input.shape[1], batch_input.shape[2]) # (B*D,L)
        #print(f'before quantum shape{y.shape}')
        if self.input_transform is not None:
            y = self.input_map(y) 
                
        y = self.quantum_layer(y) 
        #print(f'after qutantum shape {y.shape}')
        if self.out_transform is not None:
            y = self.out_map(y) 
            batch_output = y.reshape(batch_input.shape[0], batch_input.shape[1], self.out_transform)
        else:
            batch_output = y.reshape(batch_input.shape[0], batch_input.shape[1],self.num_qubits)
        
        return batch_output