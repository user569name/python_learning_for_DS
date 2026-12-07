import torch

x_data = torch.tensor([[1., 2.], [3., 4.]])#Данные тензора
w = torch.tensor([[1.0], [2.0]], requires_grad=True)#Параметр тензора


print(f"Data tensor requires_grad: {x_data.requires_grad}")
print(f"Parameter tensor requires_grad: {w.requires_grad}")
#-->
#Data tensor requires_grad: False
#Parameter tensor requires_grad: True