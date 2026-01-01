import asyncio
import websockets
from websockets.exceptions import ConnectionClosed
import json
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from src.utils.label_reversal import reverse_labels
from src.config import LABEL_REVERSAL

client_model = {}


# 生成唯一的client_id，可以根据实际需求调整
def generate_client_id():
    return f"client_{int(time.time())}_{random.randint(1000, 9999)}"


# 定义模型（客户端定义）
# 定义数据集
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


# 定义模型
def create_simple_model():
    return nn.Sequential(
        nn.Linear(10, 1)
    )


# 模型参数序列化/反序列化
def model_to_json(model):
    return json.dumps({k: v.tolist() for k, v in model.state_dict().items()})


async def json_to_model(json_data, model):
    state_dict = {k: torch.tensor(v) for k, v in json.loads(json_data).items()}
    model.load_state_dict(state_dict)
    return model


# 客户端初始化
async def init_client(ws, client_id):
    data = torch.randn(100, 10)  # 生成100个样本，每个样本10维
    labels = torch.randn(100, 1)  # 生成100个标签，每个标签1维
    dataset = create_simple_dataset(data, labels)  # 创建数据集
    model = create_simple_model()
    client_model['model'] = model
    client_model['train_loader'] = DataLoader(dataset, batch_size=32, shuffle=True)
    client_model['optimizer'] = optim.SGD(model.parameters(), lr=0.01)
    client_model['test_loader'] = DataLoader(dataset, batch_size=32, shuffle=False)
    client_model['k0'] = 5
    client_model['samples'] = 1000
    print("客户端模型创建完成...")

    init_msg = {
        'type': 'init',
        'client_id': client_id
    }
    await ws.send(json.dumps(init_msg))
    response = await ws.recv()
    response_data = json.loads(response)
    if response_data['type'] == 'init':
        print(f"收到全局模型参数: {response_data['data']}")
        # 这里可以加载全局模型参数并开始本地训练
        await json_to_model(response_data['data'], client_model['model'])
        return client_model
    else:
        print("初始化失败")
        return None


# 客户端本地训练
def local_train(model, train_loader, optimizer, num_epochs, enable_label_reversal):
    # 移除无用的self/test_dataloader参数，补充需要的入参
    # 定义必要的全局/局部变量
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enable_label_reversal = LABEL_REVERSAL["enable"]
    reversal_type = LABEL_REVERSAL["type"]
    reversal_ratio = LABEL_REVERSAL["ratio"]
    model.train()
    # 修正损失函数：回归任务用MSELoss，分类才用CrossEntropyLoss
    criterion = torch.nn.MSELoss()  
    for epoch in range(num_epochs):
        for batch in train_loader:
            data, targets = batch[:2]
            data = data.to(DEVICE)
            targets = targets.to(DEVICE)
            
            # 标签反转逻辑：使用配置参数，而非硬编码
            if enable_label_reversal:
                targets = reverse_labels(targets, reverse_type=reversal_type, reverse_ratio=reversal_ratio)
            
            # 正常训练流程
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()
    return model


# 客户端计算梯度
def compute_gradients(model, train_loader):
    model.train()
    gradients = {}
    for data, target in train_loader:
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        optimizer.zero_grad()
        output = model(data)
        loss = nn.MSELoss()(output, target)
        loss.backward()
        for name, param in model.named_parameters():
            gradients[name] = param.grad.detach().cpu().numpy()
        break  # 只计算一次梯度
    return gradients


# 客户端发送更新
async def send_update(ws, client_id, local_model_params, gradients, samples):
    update_msg = {
        'type': 'update',
        'client_id': client_id,
        'data': {
            'params': {k: v.tolist() for k, v in local_model_params.items()},
            'gradients': {k: v.tolist() for k, v in gradients.items()},
            'samples': samples
        }
    }
    if ws.open:
        await ws.send(json.dumps(update_msg))
    else:
        print("WebSocket连接已关闭，无法发送更新")
    print(f"发送本地模型参数、梯度和样本数量")


# 客户端心跳
async def send_heartbeat(ws, client_id):
    heartbeat_msg = {
        'type': 'heartbeat',
        'client_id': client_id
    }
    await ws.send(json.dumps(heartbeat_msg))


# 客户端主逻辑
async def client_main():
    client_id = generate_client_id()
    print(f"客户端ID: {client_id}")

    uri = f"ws://localhost:8765"

    try:
        async with websockets.connect(uri) as ws:
            local_model = await init_client(ws, client_id)
            if local_model is None:
                return

            while True:
                # 本地训练
                local_train_model = local_train(local_model['model'], local_model['train_loader'],
                                                local_model['optimizer'],
                                                num_epochs=1,enable_label_reversal=True)
                # 计算梯度
                gradients = compute_gradients(local_model['model'], local_model['train_loader'])
                # 发送更新
                await send_update(ws, client_id, local_model['model'].state_dict(), gradients, local_model['samples'])
                # 等待服务端返回更新后的全局模型
                if ws.open:
                    response = await ws.recv()
                    response_data = json.loads(response)
                    if response_data['type'] == 'update':
                        global_model_params = response_data['data']['params']
                        await json_to_model(global_model_params, local_train_model)
                        print(f"收到更新后的全局模型参数: {global_model_params}")
                    elif response_data['type'] == 'close':
                        print("收到服务端结束信号，训练完成")
                        break

                # 定期发送心跳
                if ws.open:
                    await send_heartbeat(ws, client_id)
                else:
                    print("WebSocket连接已关闭，无法发送心跳")
                    break
                await asyncio.sleep(5)
    except ConnectionClosed as e:
        print(f"无法连接到服务器: {e}")
    except Exception as e:
        print(f"发生其他异常: {e}")


if __name__ == '__main__':
    try:
        asyncio.run(client_main())
    except KeyboardInterrupt:
        print('客户端手动关闭')
