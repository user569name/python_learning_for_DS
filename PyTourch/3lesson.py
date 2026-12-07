#Задание z = x * y, где y = a + b
import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
x = torch.tensor(4.0, requires_grad=True)

y = a + b

z = x * y

#Graph
#    |a=2.0|        |b = 3. 0|
#       |               |
#       |               |
#       |_______________|
#               |
#             |Add|    
#               |
#          |y = a + b|
#               |
#           |y = 5.0|           |x = 4.0|
##              |                   |
#               |                   |
#               |___________________|
#                         |
#                     |Multiply|
#                         |
#                         |
#                    |z = x * y|
#                         |
#                     |z = 20.0|
print(y)
print(z)
#-->
#tensor(5., grad_fn=<AddBackward0>)
#tensor(20., grad_fn=<MulBackward0>)

print(f"grad_fn for z: {z.grad_fn}")
print(f"grad_fn for y: {y.grad_fn}")
print(f"grad_fn for a: {a.grad_fn}")
#-->
#grad_fn for z: <MulBackward0 object at 0x000001DED10225F0>
#grad_fn for y: <AddBackward0 object at 0x000001DED1020AF0>
#grad_fn for a: None