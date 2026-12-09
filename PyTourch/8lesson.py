import torch

learning_rate = 0.01
epochs = 100

X = torch.randn(epochs, 1)

W = torch.randn(1, 1, requires_grad=True)
b = torch.randn(1, requires_grad=True)

true_W = torch.tensor([[2.0]])
true_b = torch.tensor(1.0)

y_true = X @ true_W + true_b + torch.randn(epochs, 1) * 0.1


for epoch in range(epochs):
    y_hat = X @ W + b
    loss = torch.mean((y_hat - y_true)**2)

    loss.backward()

    with torch.no_grad():
        W -= learning_rate * W.grad
        b -= learning_rate * b.grad

    W.grad.zero_(); b.grad.zero_()

    if epoch % 10 == 0:
        print(f"Epoch {epoch:02d}: Loss = {loss.item(): .4f}, W = {W.item(): .3f}, b = {b.item(): .3f}")


print(f"\nFinal Parameters: W = {W.item():.3f}, b = {b.item():.3f}")
print(f"True Parameters: W = 2.000, b = 1.000")

#-->
#Epoch 00: Loss =  6.3209, W =  0.114, b = -0.654
#Epoch 10: Loss =  4.2769, W =  0.463, b = -0.378
#Epoch 20: Loss =  2.8962, W =  0.747, b = -0.148
#Epoch 30: Loss =  1.9630, W =  0.978, b =  0.044
#Epoch 40: Loss =  1.3319, W =  1.167, b =  0.203
#Epoch 50: Loss =  0.9050, W =  1.321, b =  0.336
#Epoch 60: Loss =  0.6160, W =  1.446, b =  0.447
#Epoch 70: Loss =  0.4204, W =  1.548, b =  0.539
#Epoch 80: Loss =  0.2878, W =  1.632, b =  0.616
#Epoch 90: Loss =  0.1980, W =  1.700, b =  0.680

#Final Parameters: W = 1.750, b = 0.728
#True Parameters: W = 2.000, b = 1.000