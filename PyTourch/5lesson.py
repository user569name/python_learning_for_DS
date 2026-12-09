import torch 

scores = torch.tensor([[10., 20., 30.], [5., 10., 15.]])
average_score = scores.mean()

print(f"Overall Mean: {average_score}") #-->Overall Mean: 15.0



scores_1 = torch.tensor([[10., 20., 30.], [5., 10., 15.]])
average_score_1 = scores.mean(dim=0)

print(f"По колонкам: {average_score_1}")#--> По колонкам: tensor([ 7.5000, 15.0000, 22.5000])


scores_2 = torch.tensor([[10., 20., 30.], [5., 10., 15.]])
average_score_2 = scores.mean(dim=1)

print(f"По столбцам: {average_score_2}")#-->По столбцам: tensor([20., 10.])
