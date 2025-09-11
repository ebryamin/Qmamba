import torch
from typing import Union,Tuple
def suggest_qubits(x: Union[int, torch.Tensor, Tuple[int,int]]):
    """
    Suggests the number of qubits for amplitude encoding a PyTorch tensor.

    Args:
        tensor_shape (torch.Size or tuple): The shape of the PyTorch tensor (B, L, D).

    Returns:
        int: The number of qubits required for amplitude encoding.
    """
    if isinstance(x,int):
        total_elements=x
    elif isinstance(x, torch.Tensor):
        B, L, D = x.shape
        total_elements = B * L * D
    elif isinstance(x, (tuple, list)) and len(x) == 2:
        BaLe, D = x
        total_elements = BaLe*D
    else:
        raise ValueError("Input must be a torch.Tensor or a tuple/list of (batch_len, dim).")

    
    # Calculate the number of qubits using the ceiling of log2.
    num_qubits = torch.ceil(torch.log2(torch.tensor(float(total_elements)))).item()
    
    return int(num_qubits)


def assign_dim(flag: str,values: dict):
    input_dim,output_dim=values[flag]
    num_qubit=suggest_qubits(input_dim)
    return num_qubit,output_dim