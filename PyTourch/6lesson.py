import torch

#Индексация

x = torch.arange(12).reshape(3, 4)
#tensor([[ 0,  1,  2,  3],
#        [ 4,  5,  6,  7],
#        [ 8,  9, 10, 11]])
col_1 = x[:, 0]
col_2 = x[:, 1]
col_3 = x[:, 2]
col_4 = x[:, 3]

print(f"Колонка номер 1: {col_1}")
print(f"Колонка номер 2: {col_2}")
print(f"Колонка номер 3: {col_3}")
print(f"Колонка номер 4: {col_4}")
#-->
#Колонка номер 1: tensor([0, 4, 8])
#Колонка номер 2: tensor([1, 5, 9])
#Колонка номер 3: tensor([ 2,  6, 10])
#Колонка номер 4: tensor([ 3,  7, 11])


scores = torch.tensor([[10, 0, 5, 20, 1], [1, 30, 2, 5, 0]])

best_indices = torch.argmax(scores, dim = 1)

print(f"Индексы строк с самыми большими элементами: {best_indices}")
#--> Индексы строк с самыми большими элементами: tensor([3, 1])


data = torch.tensor([[ 10,  11, 12,  13],
                     [ 20,  21, 22,  23],
                     [ 30,  31, 32, 33]])

indices_to_select = torch.tensor([[2], [0], [3]])

selected_values = torch.gather(data, dim = 1, index = indices_to_select)

print(f"Выбраный по строкам вектор: {selected_values}")
#--> Выбраный по строкам вектор: tensor([[12],[20],[33]])