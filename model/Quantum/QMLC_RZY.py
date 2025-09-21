import torch
import torch.nn as nn
import pennylane as qml

class QMLC(nn.Module):
    def __init__(self, input_Transform, out_transform, num_qubits, QML_device, num_layers, eps, kwargs): 
        super(QMLC, self).__init__() 
        self.num_qubits = num_qubits
        self.dev = qml.device(QML_device, wires=num_qubits, shots=None)

        # --- Custom amplitude-friendly ansatz ---
        def AmplitudeCompatibleLayer(weights, wires):
            # weights shape: (num_qubits, 2)
            for i, w in zip(wires, weights):
                qml.RY(w[0], wires=i)
                qml.RZ(w[1], wires=i)
            # simple entanglement (CZ ring)
            for i in range(len(wires) - 1):
                qml.CZ(wires=[i, i+1])
            qml.CZ(wires=[len(wires) - 1, 0])  # close the ring

        # --- Define QNode ---
        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def quantum_function(inputs, weights):
            # Amplitude embedding
            qml.AmplitudeEmbedding(features=inputs, wires=range(num_qubits),
                                normalize=True, pad_with=True)
            # Apply variational layers
            for layer_weights in weights:  # shape: (num_layers, num_qubits, 2)
                AmplitudeCompatibleLayer(layer_weights, wires=range(num_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(num_qubits)]

        self._quantum_circuit = quantum_function

        # Classical transforms
        self.input_transform = input_Transform
        self.out_transform = out_transform

        if self.input_transform is not None:
            self.input_map = nn.Linear(self.input_transform, num_qubits, **kwargs)
            torch.nn.init.xavier_uniform_(self.input_map.weight)
            torch.nn.init.zeros_(self.input_map.bias)

        # Define quantum layer (TorchLayer wrapper)
        q_weights_shape = {"weights": (num_layers, num_qubits, 2)}
        self.quantum_layer = qml.qnn.TorchLayer(self._quantum_circuit, q_weights_shape)

        if self.out_transform is not None:
            self.out_map = nn.Linear(num_qubits, out_transform, **kwargs)
            torch.nn.init.xavier_uniform_(self.out_map.weight)
            torch.nn.init.zeros_(self.out_map.bias)

        # Initialize quantum weights in reduced domain
        with torch.no_grad():
            for _, param in self.quantum_layer.named_parameters():
                param.uniform_(-eps, eps)

    def draw_circuit(self):
        input_size = 2**self.num_qubits
        dummy_inputs = torch.randn(input_size)
        dummy_inputs = dummy_inputs / torch.norm(dummy_inputs)
        dummy_weights = torch.randn(1, self.num_qubits, 2)  # matches new ansatz
        qml.draw_mpl(self._quantum_circuit, level='device', style='sketch')(dummy_inputs, dummy_weights)

    def forward(self, batch_input):
        # reshape for batch processing
        y = batch_input.reshape(batch_input.shape[0] * batch_input.shape[1], batch_input.shape[2]) 
        if self.input_transform is not None:
            y = self.input_map(y) 
        y = self.quantum_layer(y) 
        if self.out_transform is not None:
            y = self.out_map(y) 
            batch_output = y.reshape(batch_input.shape[0], batch_input.shape[1], self.out_transform)
        else:
            batch_output = y.reshape(batch_input.shape[0], batch_input.shape[1], self.num_qubits)
        return batch_output