import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
# import numpy as np
import matplotlib.pyplot as plt


# 模型定义
def create_simple_model():
    return nn.Sequential(
        nn.Linear(10, 1)
    )


# 数据集定义
def create_simple_dataset(data, labels):
    class SimpleDataset(Dataset):
        def __init__(self, model_data, model_labels):
            self.data = model_data
            self.labels = model_labels

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return self.data[idx], self.labels[idx]

    return SimpleDataset(data, labels)


# 客户端训练
def client_local_train(model, train_loader, optimizer, update_freq, loss_history=None):
    model.train()
    if loss_history is None:
        loss_history = []

    batch_losses = []
    for i, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = nn.MSELoss()(output, target)
        loss.backward()
        optimizer.step()
        batch_loss = loss.item()
        batch_losses.append(batch_loss)

        # 当达到更新频率时，停止本地训练并返回损失历史
        if (i + 1) % update_freq == 0 or (i + 1) == len(train_loader):
            avg_batch_loss = sum(batch_losses[-update_freq:]) / min(update_freq, len(batch_losses))
            loss_history.append(avg_batch_loss)
            print(
                f"Batch {i + 1}/{len(train_loader)}, Avg Loss: {avg_batch_loss:.6f}")  # 显示当前批次索引、总批次数以及最近 update_freq 个批次的平均损失

    return loss_history


# 获取模型参数
def get_model_params(model):
    return {k: v.cpu() for k, v in model.state_dict().items()}


# 设置模型参数
def set_model_params(model, params):
    model.load_state_dict(params)


# 服务器初始化客户端
def server_initialize_clients(global_model, clients):
    for client in clients:
        set_model_params(client['model'], global_model.state_dict())  # 把全局参数复制给每个客户端


# 服务器聚合模型
def server_aggregate_models(global_model, client_params):
    avg_params = {}
    for key in client_params[0].keys():
        avg_params[key] = sum([params[key] for params in client_params]) / len(client_params)
    global_model.load_state_dict(avg_params)


# 计算本地更新频率
def server_compute_local_update_freq(client_gradients, global_gradient, base_local_update_freq):
    local_update_freq = []
    for client_grad in client_gradients:
        distance = torch.norm(torch.cat([client_grad[k].flatten() for k in client_grad.keys()]) -
                              torch.cat([global_gradient[k].flatten() for k in global_gradient.keys()]))
        freq = base_local_update_freq * (1 + distance)
        local_update_freq.append(freq.item())
    return local_update_freq


# 绘制损失图表
def plot_losses(the_all_batch_losses, the_all_global_losses):
    # 创建一个新的图表窗口，并设置其大小为12英寸宽，6英寸高。
    plt.figure(figsize=(12, 6))

    # 绘制每个批次的损失
    # 使用 subplot 创建一个包含两个子图的图表，当前操作是在第一个子图上进行。
    plt.subplot(1, 2, 1)

    # 遍历所有轮次的批次损失历史。
    for i, batch_losses in enumerate(the_all_batch_losses):
        # 计算每个批次在整个训练过程中的位置（索引），以便在横轴上正确绘制。
        epochs = [j + i * len(batch_losses) for j in range(1, len(batch_losses) + 1)]

        # 绘制该轮次的所有批次损失曲线，并为其添加标签。
        plt.plot(epochs, batch_losses, label=f'Round {i + 1}')

    # 设置第一个子图的标题、横轴标签、纵轴标签，并添加图例。
    plt.title('Batch Loss over Rounds')  # 设置子图标题
    plt.xlabel('Batch Index')  # 设置横轴标签，表示批次索引
    plt.ylabel('Loss')  # 设置纵轴标签，表示损失值
    plt.legend()  # 添加图例，以区分不同轮次的数据

    # 绘制全局模型的平均损失
    # 使用 subplot 创建一个包含两个子图的图表，当前操作是在第二个子图上进行。
    plt.subplot(1, 2, 2)

    # 创建一个从1到轮次数目的整数序列，用于表示每一轮次的位置。
    rounds = list(range(1, len(the_all_global_losses) + 1))

    # 绘制全局模型的平均损失曲线，使用红色实线表示，并为其添加标签。
    plt.plot(rounds, the_all_global_losses, 'r-', label='Global Model Loss')

    # 设置第二个子图的标题、横轴标签、纵轴标签，并添加图例。
    plt.title('Global Model Loss over Rounds')  # 设置子图标题
    plt.xlabel('Round')  # 设置横轴标签，表示训练轮次
    plt.ylabel('Loss')  # 设置纵轴标签，表示损失值
    plt.legend()  # 添加图例，以标识全局模型损失

    # 调整子图之间的间距，确保布局紧凑且不重叠。
    plt.tight_layout()

    # 显示图表。
    plt.show()


# 计算全局模型的损失
def compute_global_loss(global_model, test_loader):
    # 将全局模型设置为评估模式。在评估模式下，某些层（如Dropout、BatchNorm）的行为会有所不同。
    global_model.eval()

    # 初始化总损失为0.0，用于累加每个批次的损失。
    total_loss = 0.0

    # 定义损失函数为均方误差损失（Mean Squared Error Loss），适用于回归问题。
    criterion = nn.MSELoss()

    # 使用上下文管理器 `torch.no_grad()` 禁用梯度计算，因为评估时不需更新模型参数。
    with torch.no_grad():
        # 遍历测试数据加载器中的每个批次。
        for data, target in test_loader:
            # 将输入数据传递给全局模型，得到预测输出。
            output = global_model(data)

            # 计算该批次的损失值。
            loss = criterion(output, target)

            # 将该批次的损失值累加到总损失中。
            total_loss += loss.item()

    # 返回平均损失，即总损失除以测试数据加载器中的批次数量。
    return total_loss / len(test_loader)


all_batch_losses = []  # 存储所有轮次中每个批次的损失历史
all_global_losses = []  # 存储每一轮次结束后全局模型的损失


# 联邦学习轮次
def server_federated_learning_round(global_model, clients, update_freq, num_rounds, test_loader):
    # 初始化两个列表用于存储每一轮次的所有批次损失和全局模型的平均损失。

    # 开始联邦学习的主要循环，迭代指定的轮次数 `num_rounds`
    for round_idx in range(num_rounds):
        # 初始化三个空列表，分别用于存储客户端的参数、梯度以及本轮次的批次损失。
        client_params = []  # 保存每个客户端的模型参数
        client_gradients = []  # 保存每个客户端的梯度信息
        round_batch_losses = []  # 收集本轮所有客户端的每个批次的损失

        # 对于每个客户端执行以下操作
        for client in clients:
            # 调用 `client_local_train` 函数进行本地训练，并根据 `update_freq` 更新频率同步。
            # `loss_history` 是客户端在这一轮中的损失历史。
            loss_history = client_local_train(client['model'], client['train_loader'], client['optimizer'], update_freq)
            # 将当前客户端的损失历史添加到 `round_batch_losses` 中，以记录这一轮所有客户端的损失。
            round_batch_losses.extend(loss_history)

            # 获取并保存客户端模型的参数和梯度，以便稍后聚合和分析。
            client_params.append(get_model_params(client['model']))
            client_gradients.append({k: v.grad.clone() for k, v in client['model'].named_parameters()})

        # 初始化一个字典 `global_gradient` 来存储全局梯度，并通过累加所有客户端的梯度来计算平均梯度。
        global_gradient = {k: torch.zeros_like(v) for k, v in global_model.named_parameters()}
        for client_grad in client_gradients:
            for k in global_gradient.keys():
                global_gradient[k] += client_grad[k] / len(clients)

        # 根据客户端梯度与全局梯度之间的距离调整每个客户端的本地更新频率。
        local_update_freq = server_compute_local_update_freq(client_gradients, global_gradient, update_freq)

        # 使用 `server_aggregate_models` 函数来聚合所有客户端的模型参数，更新全局模型。
        server_aggregate_models(global_model, client_params)

        # 将全局模型的最新参数设置给每个客户端，并根据计算出的本地更新频率更新每个客户端的 `update_freq` 值。
        for client, freq in zip(clients, local_update_freq):
            set_model_params(client['model'], global_model.state_dict())
            client['update_freq'] = freq

        # 将当前轮次的批次损失添加到 `all_batch_losses` 列表中。
        all_batch_losses.append(round_batch_losses)

        # 计算并记录全局模型在这轮结束后的损失。
        global_loss = compute_global_loss(global_model, test_loader)
        all_global_losses.append(global_loss)

        # 打印当前轮次的信息，包括轮次编号和全局模型的损失。
        print(f"Round {round_idx + 1} completed. Global Loss: {global_loss:.6f}")


def main():
    # 数据生成
    data = torch.randn(1000, 10)
    labels = torch.randn(1000, 1)
    dataset = create_simple_dataset(data, labels)
    # train_loader = DataLoader(paper, batch_size=32, shuffle=True)
    test_loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # 创建客户端
    num_clients = 3
    clients = []
    for i in range(num_clients):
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
            'update_freq': 5  # 使用 update_freq 替代 k0
        })

    # 创建服务器
    global_model = create_simple_model()
    update_freq = 5  # 初始更新频率

    # 初始化客户端
    server_initialize_clients(global_model, clients)

    # 开始联邦学习
    server_federated_learning_round(global_model, clients, update_freq, 20, test_loader)
    plot_losses(all_batch_losses, all_global_losses)


if __name__ == "__main__":
    main()
