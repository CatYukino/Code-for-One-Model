import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from neuralop.models import FNO1d
import pandas as pd
import pickle

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

torch.manual_seed(0)
np.random.seed(0)
torch.cuda.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cuda")

# 读取数据
df_cumulative_train = pd.read_excel("D:/python project/target2/real data 1/Ex1_new/train_H_0815.xlsx", header = None)
df_Rt_train = pd.read_excel("D:/python project/target2/real data 1/Ex1_new/train_Rt_0815.xlsx", header = None)
df_cumulative_test = pd.read_excel("D:/python project/target2/real data 1/Ex1_new/test_H_0815.xlsx", header = None)
df_Rt_test = pd.read_excel("D:/python project/target2/real data 1/Ex1_new/test_Rt_0815.xlsx", header = None)


data_cumulative_train = [
    torch.tensor(row.values, device = device)
    for _, row in df_cumulative_train.iterrows()
]

data_Rt_train = [
    torch.tensor(row.values, device = device)
    for _, row in df_Rt_train.iterrows()
]

data_cumulative_test = [
    torch.tensor(row.values, device = device)
    for _, row in df_cumulative_test.iterrows()
]

data_Rt_test = [
    torch.tensor(row.values, device = device)
    for _, row in df_Rt_test.iterrows()
]


train_cumulative = torch.stack(data_cumulative_train).unsqueeze(1)
train_Rt = torch.stack(data_Rt_train).unsqueeze(1)
test_cumulative = torch.stack(data_cumulative_test).unsqueeze(1)
test_Rt = torch.stack(data_Rt_test).unsqueeze(1)


class RtDataset(Dataset):
    def __init__(self, x, y):
        self.x = x.float()
        self.y = y.float()

    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, i):
        return self.x[i], self.y[i]
    
train_loader = DataLoader(RtDataset(train_cumulative, train_Rt), batch_size = 5)
test_loader = DataLoader(RtDataset(test_cumulative, test_Rt), batch_size = 2)

class FNO1dPositive(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.fno = FNO1d(*args, **kwargs)
        self.act = nn.Softplus()

    def forward(self, x):
        u = self.fno(x)
        return self.act(u)
    
model = FNO1dPositive(
    in_channels = 1,
    out_channels = 1,
    hidden_channels = 32,
    n_modes_height = 1,
    n_layers = 4
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr = 1e-4)
loss_fn = nn.MSELoss()
n_epochs = 8000

for epoch in range(n_epochs):
    model.train()
    total_loss = 0.0
    
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # if epoch % 10 == 0:
    #     print(f"Epoch {epoch:3d} | Train MSE: {total_loss/len(train_loader):.6f}")

optimizer_bfgs = torch.optim.LBFGS(model.parameters(), lr = 1e-3, max_iter = 40, history_size= 10)
def closure():
    optimizer_bfgs.zero_grad()
    total_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        total_loss += loss.item()
    return loss

max_bfgs_iter = 100
for i in range(max_bfgs_iter):
    loss = optimizer_bfgs.step(closure)
    print(f"Iteration {i+1} | Loss: {loss.item():.6f}")

test_losses = []
preds = []
trues = []

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        p = model(x)
        test_losses.append(loss_fn(p, y).item())
        preds.append(p.squeeze(1).cpu())
        trues.append(y.squeeze(1).cpu())

print(f"\n Average Test MSE: {np.mean(test_losses):.6f}")

train_losses = []
preds_train = []
trues_train = []

with torch.no_grad():
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        p = model(x)
        train_losses.append(loss_fn(p, y).item())
        preds_train.append(p.squeeze(1).cpu())
        trues_train.append(y.squeeze(1).cpu())


model.eval()
plt.plot(trues_train[6][0].cpu(), color = 'blue')
plt.plot(preds_train[6][0].cpu(), color = 'red')
plt.show()

# with torch.no_grad():
#     plt.plot(trues_train[0][2], color = 'blue')
#     plt.plot(preds_train[0][2], color = 'red')
#     plt.show()

# save_dir = "D:/python project/target2/real data 1/Ex1_new"
# model_path = os.path.join(save_dir, "model_FNO_real data 1 new.pth")
# torch.save(model.state_dict(), model_path)

# model_config = {
#     'in_channels' : 1,
#     'out_channels' : 1,
#     'hidden_channels' : 32,
#     'n_modes_height' : 1,
#     'n_layers' : 4
# }
# config_path = os.path.join(save_dir, 'FNO_real data 1 new.pkl')
# with open(config_path, 'wb') as f:
#     pickle.dump(model_config, f)



# all_preds = torch.cat(preds_train, dim = 0)
# np1 = all_preds.numpy()
# df1 = pd.DataFrame(np1)
# df1.to_excel("D:/python project/target2/real data 1/Ex1_new/train_pred_Rt_0821.xlsx", index = False)

# all_preds_test = torch.cat(preds, dim = 0)
# np2 = all_preds_test.numpy()
# df2 = pd.DataFrame(np2)
# df2.to_excel("D:/python project/target2/real data 1/Ex1_new/test_pred_Rt_0821.xlsx", index = False)


# 噪音测试
# df_test_noise_sum = pd.read_excel("D:/python project/target2/real data 1/Ex2/test_noisy_H.xlsx", header = None)
# test_noise_cumulative = [
#     torch.tensor(row.values, device = device)
#     for _, row in df_test_noise_sum.iterrows()
# ]
# df_test_noise_Rt = pd.read_excel("D:/python project/target2/real data 1/Ex2/test_noisy_Rt.xlsx", header = None)
# test_noise_Rt = [
#     torch.tensor(row.values, device = device)
#     for _, row in df_test_noise_Rt.iterrows()
# ]
# test_cumulative_noisy = torch.stack(test_noise_cumulative).unsqueeze(1)
# test_Rt_noisy = torch.stack(test_noise_Rt).unsqueeze(1)
# test_loader_noisy = DataLoader(RtDataset(test_cumulative_noisy, test_Rt_noisy), batch_size = 6)
# test_losses_noisy = []
# preds_noisy = []
# trues_noisy = []

# with torch.no_grad():
#     for x, y in test_loader_noisy:
#         x, y = x.to(device), y.to(device)
#         p = model(x)
#         test_losses_noisy.append(loss_fn(p, y).item())
#         preds_noisy.append(p.squeeze().cpu())
#         trues_noisy.append(y.squeeze().cpu())

# model.eval()
# plt.plot(trues_noisy[0][5].cpu(), color = 'blue')
# plt.plot(preds_noisy[0][5].cpu(), color = 'red')
# plt.show()


# df_true_train = pd.read_excel("D:/python project/target2/real data 1/Ex1/train_Rt.xlsx", header = None)
# df_pred_train = pd.read_excel("D:/python project/target2/real data 1/Ex1/train_pred_Rt.xlsx", header = None)
# df_true_test = pd.read_excel("D:/python project/target2/real data 1/Ex1/test_Rt.xlsx", header = None)
# df_pred_test = pd.read_excel("D:/python project/target2/real data 1/Ex1/test_pred_Rt.xlsx", header = None)
# df_true_test_noisy = pd.read_excel("D:/python project/target2/real data 1/Ex2/test_noisy_Rt.xlsx", header = None)
# df_pred_test_noisy = pd.read_excel("D:/python project/target2/real data 1/Ex2/test_pred_noisy_Rt.xlsx", header = None)

# data_true_train = df_true_train.values
# data_pred_train = df_pred_train.values
# data_true_test = df_true_test.values
# data_pred_test = df_pred_test.values
# data_true_test_noisy = df_true_test_noisy.values
# data_pred_test_noisy = df_pred_test_noisy.values

# MSE_test = []
# MSE_train = []
# MSE_test_noisy = []
# for i in range(183):
#     mse = np.mean((data_true_train[i] - data_pred_train[i]) ** 2)
#     MSE_train.append(mse)

# for i in range(7):
#     mse = np.mean((data_true_test[i] - data_pred_test[i]) ** 2)
#     MSE_test.append(mse)

# for i in range(7):
#     mse = np.mean((data_true_test_noisy[i] - data_pred_test_noisy[i]) ** 2)
#     MSE_test_noisy.append(mse)

# MSE_test_noisy

# df11 = pd.DataFrame({
#     'MSE_train':MSE_train
# })
# df22 = pd.DataFrame({
#     'MSE_test':MSE_test
# })
# df33 = pd.DataFrame({
#     'MSE_test_noisy':MSE_test_noisy
# })

# with pd.ExcelWriter('D:/python project/target2/real data 1/Ex2/MSE_all.xlsx') as writer:
#     df11.to_excel(writer, sheet_name='MSE_train', index=False)
#     df22.to_excel(writer, sheet_name='MSE_test', index=False)
#     df33.to_excel(writer, sheet_name='MSE_test_noisy', index=False)