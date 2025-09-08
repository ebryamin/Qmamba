import math 
from model.utils.expand import expand_rates
d_model=784
log_x=math.log2(d_model)
num_qubit=math.ceil(log_x)
expand=0.1666
d_inner=expand*d_model
br_d_inner=math.ceil(d_inner)
print(f'x is {d_model} and the log of it is {log_x} and the number of qubits is: {num_qubit}')
print(f'd_inner is {d_inner} and the int of it is: {br_d_inner}')

scale_dic=expand_rates(d_model=d_model,resolution=100)
print(scale_dic)