import torch

#Прямая инициальзация
data = [[1, 2, 3], [4, 5, 6]]
my_tensor = torch.tensor(data)
print(my_tensor)
#-->
#tensor([[1, 2, 3],
#        [4, 5, 6]])


#Тензор с случайными числами
shape = (2, 3)
ones = torch.ones(shape)
zeros = torch.zeros(shape)
random = torch.randn(shape)
print(f"Random Tensor: \n {random}")
#-->
#Random Tensor: 
# tensor([[-0.0052,  1.0582, -1.4848],
#        [-0.1304,  0.5889,  1.2343]])



#копирование существующего тензора и подстановка случайных чисел
template = torch.tensor([[1, 2], [3, 4]])
rand_like = torch.randn_like(template, dtype=torch.float)

print(f"Template Tensor: \n {template}\n")
print(f"Randn_like Tensor: \n {rand_like}\n")
#-->
#Template Tensor: 
# tensor([[1, 2],
#        [3, 4]])

#Randn_like Tensor: 
# tensor([[0.9646, 0.7447],
#        [1.1527, 0.8856]])



#Все основные характеристеки тензора
tensor = torch.randn(2, 3)

print(f"Shape: {tensor.shape}")
print(f"Datatype: {tensor.dtype}")
print(f"Device: {tensor.device}")
#-->
#Shape: torch.Size([2, 3])
#Datatype: torch.float32
#Device: cpu