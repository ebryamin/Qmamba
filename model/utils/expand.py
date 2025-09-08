import math

def expand_calculator(d_model,scale):
    log_x=math.log2(d_model)
    num_qubit=math.ceil(log_x)
    d_inner=scale*d_model
    br_d_inner=math.ceil(d_inner)
    if br_d_inner < num_qubit:
        br_d_inner=num_qubit
    
    return br_d_inner,num_qubit
def expand_rates(d_model,resolution):
    scales={}
    for i in range(1,resolution):
        scale=1/i
        br_d_inner,num_qubit=expand_calculator(d_model=d_model,scale=scale)
        if br_d_inner!=num_qubit:
            scales[br_d_inner]=scale
    return scales