import pennylane as qml
import matplotlib.pyplot as plt

dev = qml.device('default.qubit', wires=2, shots=1000)
@qml.qnode(dev)
def circ_1(num_layer,weights,num_qubit):
    for j in range(num_qubit):
        for i in range(num_layer):
            qml.RX(weights[0,0], wires=j)
            qml.RZ(weights[i,j], wires=j)
    return [qml.expval(qml.PauliZ(wires=i)) for i in range(num_qubit)]



