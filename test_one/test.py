import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np


# 模型定义 返回一个顺序容器，包含多个线性层，按顺序堆叠多个神经网络层
# nn.Sequential()是一个有序的容器，神经网络层按照顺序添加到容器中，前一层输出作为后一层的输入
# nn.Linear()是一个全连接层，它接受一个输入张量并输出一个线性变换后的张量
def create_simple_model():
    return nn.Sequential(
        nn.Linear(10, 1)
    )


# 数据集定义
# Dataset是一个抽象类，继承自torch.utils.data.Dataset 需要实现__len__()和__getitem__()方法
# __init__()方法用于初始化数据集，__len__()方法返回数据集的大小，__getitem__()方法返回指定索引的数据
# 返回数据集示例
def create_simple_dataset(data, labels):
    class SimpleDataset(Dataset):
        def __init__(self, data, labels):
            self.data = data
            self.labels = labels

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return self.data[idx], self.labels[idx]

    return SimpleDataset(data, labels)


# 客户端训练
# 训练模型，返回模型参数
# 参数：model：模型，train_loader：训练数据加载器，optimizer：优化器，num_epochs：训练轮数
# model.train()：将模型设置为训练模式，
# nn.MSELoss()：均方误差损失函数，
# loss.backward()：反向传播，
# optimizer.step()：更新模型参数
# optimizer.zero_grad()：清空梯度
def client_local_train(model, train_loader, optimizer, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = nn.MSELoss()(output, target)
            loss.backward()
            optimizer.step()


# 获取模型参数
# 返回模型参数字典，将模型参数转换为cpu类型
def get_model_params(model):
    return {k: v.cpu() for k, v in model.state_dict().items()}


# 设置模型参数
# 将参数字典加载到模型中
def set_model_params(model, params):
    model.load_state_dict(params)


# 服务器初始化客户端
# 将全局模型参数加载到客户端模型中
def server_initialize_clients(global_model, clients):
    for client in clients:
        set_model_params(client['model'], global_model.state_dict())


# 服务器聚合模型
def server_aggregate_models(global_model, client_params):
    avg_params = {}
    print(client_params)
    for key in client_params[0].keys():
        avg_params[key] = sum([params[key] for params in client_params]) / len(client_params)
    global_model.load_state_dict(avg_params)


# 计算本地更新频率
def server_compute_local_update_freq(client_gradients, global_gradient, base_local_update_freq):
    local_update_freqs = []
    for client_grad in client_gradients:
        distance = torch.norm(torch.cat([client_grad[k].flatten() for k in client_grad.keys()]) -
                              torch.cat([global_gradient[k].flatten() for k in global_gradient.keys()]))
        freq = base_local_update_freq * (1 + distance)
        local_update_freqs.append(freq.item())
    return local_update_freqs


# 联邦学习轮次
def server_federated_learning_round(global_model, clients, k0, num_rounds):
    for round_idx in range(num_rounds):
        client_params = []
        client_gradients = []
        for client in clients:
            client_local_train(client['model'], client['train_loader'], client['optimizer'],
                               int(k0))
            client_params.append(get_model_params(client['model']))
            client_gradients.append({k: v.grad.clone() for k, v in client['model'].named_parameters()})

        global_gradient = {k: torch.zeros_like(v) for k, v in global_model.named_parameters()}
        for client_grad in client_gradients:
            for k in global_gradient.keys():
                global_gradient[k] += client_grad[k] / len(clients)

        local_update_freqs = server_compute_local_update_freq(client_gradients, global_gradient, k0)
        server_aggregate_models(global_model, client_params)
        for client, freq in zip(clients, local_update_freqs):
            set_model_params(client['model'], global_model.state_dict())
            client['k0'] = freq
        print(f"Round {round_idx + 1} completed.")


def main():
    # 数据生成
    data = torch.randn(1000, 10) # 1000个样本，每个样本10维
    labels = torch.randn(1000, 1) # 1000个标签，每个标签1维
    dataset = create_simple_dataset(data, labels)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True) # 训练数据加载器
    test_loader = DataLoader(dataset, batch_size=32, shuffle=False) # 测试数据加载器

    # 创建客户端
    num_clients = 3
    clients = []
    for i in range(num_clients):
        print("Creating client", i)
        client_dataset = create_simple_dataset(data[i * 100:(i + 1) * 100], labels[i * 100:(i + 1) * 100])
        client_train_loader = DataLoader(client_dataset, batch_size=32, shuffle=True)
        client_test_loader = DataLoader(client_dataset, batch_size=32, shuffle=False)
        client_model = create_simple_model()
        client_optimizer = optim.SGD(client_model.parameters(), lr=0.01)
        clients.append({
            'id': i,
            'model': client_model,
            'train_loader': client_train_loader,
            'test_loader': client_test_loader,
            'optimizer': client_optimizer,
            'k0': 5
        })

    # 创建服务器
    global_model = create_simple_model()
    k0 = 5

    # 初始化客户端
    server_initialize_clients(global_model, clients)

    # 开始联邦学习
    server_federated_learning_round(global_model, clients, k0, 10)


if __name__ == "__main__":
    main()