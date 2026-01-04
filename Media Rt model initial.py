import torch
import os
import pickle
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torchdiffeq import odeint
from neuralop.models import FNO1d
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


torch.manual_seed(0)
np.random.seed(0)
torch.cuda.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cuda")

# 生成训练数据
# 模型3：media impact model
# 现在将初值也设置为变量，比较不同初值，不同参数下的效果

# 定义参数，时间，初值
gamma = 0.1
n_groups = 150
t1 = torch.linspace(0, 20, 100, device = device)

true_alphas = torch.rand(n_groups, device = device) * 0.5 + 0.2 # [0.2, 0.7]
true_betas = -torch.rand(n_groups, device = device) * 0.5 - 0.2 # [0.2, 0.7]
true_K = torch.rand(n_groups, device = device) * 30 + 50 # [50, 80]
true_I0 = torch.rand(n_groups, device = device) * 0.04 + 0.08 # [0.08, 0.12]

data_H = []
data_I = []
data_Rt = []

# 定义模型
def I_media(t, y, alpha, beta, K):
    I, H = y
    dIdt = alpha * torch.exp(beta * I) * (1 - I / K)
    dHdt = alpha * torch.exp(beta * I) * (1 - I / K) + gamma * I
    return torch.stack([dIdt, dHdt])

with torch.no_grad():
    for alpha, beta, K, I0 in zip(true_alphas, true_betas, true_K, true_I0):
        I_init = torch.tensor(I0, device = device)
        H_init = torch.tensor(I0, device = device)
        y0 = torch.stack([I_init, H_init])
        sol = odeint(lambda t, y:I_media(t, y, alpha, beta, K), y0, t1)
        I, H = sol[:, 0], sol[:, 1]
        Rt = 10 * alpha * torch.exp(beta * I) * (1 - I / K) + 1
        data_H.append(H)
        data_I.append(I)
        data_Rt.append(Rt)

# 搭建神经网络
class RtEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, H):
        return self.net(H)

# 准备数据
loss_fn = nn.MSELoss()
Rt_result = []

for k in range(n_groups):
    model = RtEstimator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

    for epoch in range(6000):
        model.train()
        H_input = data_H[k].unsqueeze(1).to(device)
        Rt_target = data_Rt[k].unsqueeze(1).to(device)

        Rt_pred = model(H_input)
        loss = loss_fn(Rt_pred, Rt_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # if epoch % 500 == 0:
        #     print(f"Epoch {epoch} | Loss: {loss.item():.6f}")
        
    Rt_result.append(model(data_H[k].unsqueeze(1)).squeeze())

# 建立FNO训练数据
input_tensor = torch.stack(data_H).unsqueeze(1).to(device)
target_tensor = torch.stack(Rt_result).detach().unsqueeze(1).to(device)

class MyDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs.float()
        self.targets = targets.float()

    def __len__(self):
        return self.inputs.shape[0]
    
    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]
    
dataset = MyDataset(input_tensor, target_tensor)
dataloader = DataLoader(dataset, batch_size = 2, shuffle = True)

# 建立FNO
model_FNO = FNO1d(
    in_channels = 1,
    out_channels = 1,
    hidden_channels = 64,
    n_modes_height = 64,
    n_layers = 4
).to(device)

# 训练FNO
optimizer_FNO = torch.optim.Adam(model_FNO.parameters(), lr = 1e-4)
loss_fn_FNO = nn.MSELoss()

for epoch in range(300):
    model_FNO.train()
    total_loss = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        pred = model_FNO(x)
        loss = loss_fn_FNO(pred, y)

        optimizer_FNO.zero_grad()
        loss.backward()
        optimizer_FNO.step()
        total_loss += loss.item()

    if epoch % 10 == 0:
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch} | Avg Loss: {avg_loss:.6f}")

optimizer_FNO_bfgs = torch.optim.LBFGS(model_FNO.parameters(), lr = 1.0, max_iter = 30, history_size = 10)

def closure():
    optimizer_FNO_bfgs.zero_grad()
    total_loss = 0.0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        pred = model_FNO(x)
        loss = loss_fn_FNO(pred, y)
        loss.backward()
        total_loss += loss.item()
    return loss

max_bfgs_iter = 40
for i in range(max_bfgs_iter):
    loss = optimizer_FNO_bfgs.step(closure)
    print(f"[L-BFGS] Iteration {i+1} | Loss: {loss.item():.6f}")


# 模型测试
torch.manual_seed(0)
alpha_test = torch.rand(10, device = device) * 0.5 + 0.2
beta_test = -torch.rand(10, device = device) * 0.5 - 0.2
K_test = torch.rand(10, device = device) * 30 + 50
I0_test = torch.rand(10, device = device) * 0.04 + 0.08
test_H = []
test_Rt = []
pred_Rt = []
MSE_test = []

with torch.no_grad():
    for alpha, beta, K, I0 in zip(alpha_test, beta_test, K_test, I0_test):
        I_init = torch.tensor(I0, device = device)
        H_init = torch.tensor(I0, device = device)
        y0 = torch.stack([I_init, H_init])
        sol = odeint(lambda t, y:I_media(t, y, alpha, beta, K), y0, t1)
        I, H = sol[:, 0], sol[:, 1]
        Rt = 10 * alpha * torch.exp(beta * I) * (1 - I / K) + 1

        input_H = H.unsqueeze(0).unsqueeze(0).float().to(device)
        Rt_pred = model_FNO(input_H).squeeze()

        test_H.append(H)
        test_Rt.append(Rt)
        pred_Rt.append(Rt_pred)

        mse = nn.MSELoss()(Rt_pred, Rt)
        MSE_test.append(mse.item())



plt.figure(figsize = (10, 6))
for idx in range(3):
    plt.plot(t1.cpu(), test_Rt[idx].cpu(), label = f"True $R_t$ Sample {idx + 1}", linewidth = 2)
    plt.plot(t1.cpu(), pred_Rt[idx].cpu(), label = f"Predicted $R_t$ Sample {idx + 1}", linestyle = '--')
plt.title("Media Model: Prediction of $R_t$ for Test Samples")
plt.xlabel("Time")
plt.ylabel("$R_t$")
plt.legend()
plt.grid(True)
# plt.tight_layout()
# plt.show()

inset_ax = plt.axes([0.6, 0.35, 0.3, 0.3])
inset_ax.boxplot(MSE_test)
inset_ax.set_title("Test Loss (MSE)")
inset_ax.set_xticks([1])
inset_ax.set_xticklabels(["10 Samples"])

plt.tight_layout()
plt.show()

# save_dir = r"D:/中期"
# save_path = os.path.join(save_dir, "model_FNO_media.pth")
# torch.save(model_FNO.state_dict(), save_path)
# print(f"Model state_dict saved to {save_path}")

# save_dir = "D:/python project/target2/Media Rt"
# model_path = os.path.join(save_dir, "model_FNO_media_initial.pth")
# torch.save(model_FNO.state_dict(), model_path)

# model_config = {
#     'in_channels' : 1,
#     'out_channels' : 1,
#     'hidden_channels' : 64,
#     'n_modes_height' : 64,
#     'n_layers' : 4
# }
# config_path = os.path.join(save_dir, 'FNO_media_initial_config.pkl')
# with open(config_path, 'wb') as f:
#     pickle.dump(model_config, f)


# np1 = torch.stack(Rt_result).cpu().detach().numpy()
# df1 = pd.DataFrame(np1)
# df1.to_excel("D:/python project/target2/Media Rt/Ex2/Rt_result_initial.xlsx", index = False)
# df1[0]

# MSE_test_new = []
# MSE_train = []
# for i in range(10):
#     mse = np.mean((test_Rt[i].cpu().numpy() - pred_Rt[i].cpu().numpy()) ** 2)
#     MSE_test_new.append(mse)

# for i in range(150):
#     mse = np.mean((data_Rt[i].cpu().numpy() - Rt_result[i].cpu().detach().numpy()) ** 2)
#     MSE_train.append(mse)

# df11 = pd.DataFrame({
#     'MSE_train':MSE_train
# })
# df22 = pd.DataFrame({
#     'MSE_test':MSE_test_new
# })

# with pd.ExcelWriter('D:/python project/target2/Media Rt/Ex2/MSE_me.xlsx') as writer:
#     df11.to_excel(writer, sheet_name='MSE_train', index=False)
#     df22.to_excel(writer, sheet_name='MSE_test', index=False)