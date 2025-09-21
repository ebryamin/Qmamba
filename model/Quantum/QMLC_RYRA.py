import torch
import torch.nn as nn
import pennylane as qml
import math

class QMLC(nn.Module):
    def __init__(self, input_dim, out_dim, num_qubits, QML_device, num_layers, eps, kwargs):
        super(QMLC, self).__init__()
        self.dev = qml.device(QML_device, wires=num_qubits, shots=None)
        self.num_qubits = num_qubits
        self.out_dim = out_dim
        
        # Define a linear layer to preprocess the input for the quantum circuit
        self.pre_proj = nn.Linear(input_dim, num_qubits, **kwargs)
        
        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def quantum_function(inputs, weights):
            # Step 1: Data Encoding using a series of rotation gates
            for i in range(self.num_qubits):
                qml.RY(inputs[i], wires=i)
            
            # Step 2: Variational Ansatz (RealAmplitudes)
            qml.RealAmplitudes(weights=weights, wires=range(self.num_qubits))

            return [qml.expval(qml.PauliZ(i)) for i in range(self.num_qubits)]
        
        self._quantum_circuit = quantum_function
        
        q_weights_shape = {'weights': (num_layers, num_qubits, 3)}
        self.quantum_layer = qml.qnn.TorchLayer(self._quantum_circuit, q_weights_shape)
        
        # Define the output mapping layer
        self.out_map = nn.Linear(num_qubits, self.out_dim, **kwargs)

        with torch.no_grad():
            for _, param in self.quantum_layer.named_parameters():
                param.uniform_(-eps, eps)

    def forward(self, batch_input):
        y = batch_input.reshape(batch_input.shape[0] * batch_input.shape[1], batch_input.shape[2])
        
        # Apply the pre-projection layer to get the data into the right dimension
        y = self.pre_proj(y)
        
        # Pass the preprocessed data to the quantum circuit
        y = self.quantum_layer(y)
        
        # Map the output of the quantum circuit to the required dimension
        y = self.out_map(y)
        
        batch_output = y.reshape(batch_input.shape[0], batch_input.shape[1], self.out_dim)
        
        return batch_output