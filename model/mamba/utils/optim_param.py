from collections import defaultdict
import re


def group_parameters(model):
    groups = defaultdict(list)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # skip frozen parameters

        if "in_proj.model.quantum_layer" in name:
            groups["in_proj_quantum"].append(param)

        elif "x_proj.model.quantum_layer" in name:
            groups["x_proj_quantum"].append(param)

        elif "out_proj.model.quantum_layer" in name:
            groups["out_proj_quantum"].append(param)
        
        else:
            groups["others"].append(param)

    return groups




def group_parameters_by_layer(model):
    groups = defaultdict(list)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # only include trainable params

        match = re.search(r"layers\.(\d+)\.mixer\.(\w+)_proj\.model\.quantum_layer", name)
        if match:
            layer_idx, proj_type = match.groups()  # e.g. ('0', 'in')
            key = f"layer{layer_idx}_{proj_type}_quantum"
            groups[key].append(param)

    return groups