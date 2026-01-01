import random
import numpy as np
import websockets
import websockets.exceptions
from websockets.exceptions import ConnectionClosed
from collections import Counter
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
import asyncio
import time
from torchvision import datasets, transforms
import json
import src.config as cf
from model import Network
from concurrent.futures import ThreadPoolExecutor

heartbeat_interval = 10  # 心跳间隔时间（秒）

def get_train_data(sigma, n):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(root='./mnist_images/train', transform=transform)
    label_to_select = random.sample(range(10), sigma)
    label_indices = [i for i in range(len(dataset)) if dataset.samples[i][1] in label_to_select]
    indices = random.sample(label_indices, n)
    train_dataset = Subset(dataset, indices)
    return train_dataset


def initialize_model(device, train_dataset):
    model = Network().to(device)
    optimizer = optim.Adam(model.parameters(), lr=cf.fl_config['learn_rate'])
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_dataset, batch_size=cf.fl_config['batch_size'], shuffle=True)
    return {
        'model': model,
        'optimizer': optimizer,
        'criterion': criterion,
        'train_loader': train_loader
    }


async def cluster_select(ws, global_model, device, client_model, client_label):
    selected_cluster = np.zeros(cf.fl_config['cluster'])
    for i in range(cf.fl_config['cluster']): 
        model_params = {k: torch.tensor(v).to(device) if isinstance(v, list) else int(v) for k, v in global_model[i].items()}
        selected_cluster[i] = loss_function(model_params, client_model, device)
    select_vector = np.argmin(selected_cluster)
    active_metric = metric(client_label)
    send_msg = {
        'type': 'selected_cluster',
        'data': {
            'selected_cluster': int(select_vector),
            'active_metric': active_metric
        }
    }
    await ws.send(json.dumps(send_msg))


async def local_train(ws, device, client_model, client_label):
    best_accuracy, send_params = 0.0, None
    for epoch in range(cf.fl_config['epoch']):
        print(f"客户端 Epoch {epoch + 1}\n-------------------------------")
        model = client_model['model']
        train_loader = client_model['train_loader']
        criterion = client_model['criterion']
        optimizer = client_model['optimizer']

        model.train()  # 设置为训练模式
        train_loss, correct, total = 0.0, 0, 0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            predict = model(x)
            loss = criterion(predict, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            correct += (predict.argmax(1) == y).type(torch.float).sum().item()
            total += len(x)

            if batch_idx > 0 and batch_idx % 100 == 0:
                current_loss = train_loss / (batch_idx + 1)
                current_accuracy = correct / total
                print(
                    f"客户端 Train: [{total:>5d}/{len(train_loader.dataset):>5d}] "
                    f"Loss: {current_loss:>7f} "
                    f"Acc: {current_accuracy:>8f}"
                )

        # 计算整个 epoch 的平均损失和准确率
        train_loss /= len(train_loader)
        train_accuracy = correct / len(train_loader.dataset)

        if train_accuracy > best_accuracy:
            best_accuracy = train_accuracy
            send_params = model.state_dict()
        print(f"客户端 Epoch {epoch + 1} 保存最佳模型参数, 准确率: {best_accuracy}")
    # 将模型参数转换为可以序列化的格式
    serializable_params = {k: v.cpu().numpy().tolist() if isinstance(v, torch.Tensor) else int(v) for k, v in send_params.items()}

    msg = json.dumps({
        'type': 'local_train',
        'data': {
            'params': serializable_params
        }
    })

    # 重置数据集
    new_dataset = get_net_dataset(client_label)
    client_model['train_loader'] = DataLoader(new_dataset, batch_size=cf.fl_config['batch_size'], shuffle=True)

    # 发送训练结果
    await ws.send(msg)


def loss_function(cluster_model, client_model, device):
    model = client_model['model']
    original_params = model.state_dict()  # 保存当前模型参数
    model.load_state_dict(cluster_model)
    model.eval()
    val_loss, val_sample = 0, 0
    with torch.no_grad():
        for data, target in client_model['train_loader']:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = client_model['criterion'](output, target)
            val_loss += loss.item() * data.size(0)
            val_sample += data.size(0)
    avg_loss = val_loss / val_sample
    print(f'该集群参数对于模型的损失值: {avg_loss}')
    model.load_state_dict(original_params)  # 恢复原始模型参数
    return avg_loss


def metric(client_label):
    label_counts = Counter(client_label)
    most_common_label = label_counts.most_common(1)[0][1]
    return most_common_label / len(client_label)


def get_net_dataset(client_label):
    zeta_rate = random.uniform(0, 1)
    if zeta_rate <= cf.fl_config['zeta']:
        train_dataset = get_train_data(10, cf.fl_config['image_pre_client'])
    else:
        train_dataset = get_train_data(cf.fl_config['sigma'], cf.fl_config['image_pre_client'])
    client_label[:] = [label for _, label in train_dataset]
    return train_dataset


async def send_heartbeat(ws):
    while True:
        try:
            await ws.send(json.dumps({'type': 'heartbeat', 'data': {'heartbeat': 'ping'}}))
            await asyncio.sleep(heartbeat_interval)
        except websockets.exceptions.ConnectionClosed:
            print("连接关闭，停止发送心跳")
            break


async def client():


    max_retry_times = 40  # 最大重连次数
    uri = "ws://localhost:8765"

    while True:
        try:
            max_retry_times -= 1
            if max_retry_times <= 0:
                print(f"客户端重连次数超过限制，客户端退出")
                return
            async with websockets.connect(uri, max_size=2 ** 22 * 10, ping_timeout=120, ping_interval=120) as ws:
                print(f"客户端连接成功")
                max_retry_times = 10
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                client_label = []
                train_dataset = get_net_dataset(client_label)
                client_model = initialize_model(device, train_dataset)
                # 启动心跳任务
                heartbeat_task = asyncio.create_task(send_heartbeat(ws))

                while True:
                    try:
                        message = await ws.recv()
                        msg = json.loads(message)
                        if msg['type'] == 'train_local_model':
                            print(f"客户端收到服务器全局模型, 开始本地训练")
                            await local_train(ws, device, client_model, client_label)
                        elif msg['type'] == 'cluster_select':
                            print(f"客户端收到服务器集群选择信息, 客户端选择所属集群")
                            print(msg['data']['current_algorithm'])
                            if msg['data']['current_algorithm'] == 0:
                                global_model = msg['data']['global_model']
                            else:
                                global_model = msg['data']['global_models']
                            await cluster_select(ws, global_model, device, client_model, client_label)
                        elif msg['type'] == 'heartbeat':
                            print('ping')
                            await asyncio.sleep(0.5)
                            await ws.send(json.dumps({'type': 'heartbeat', 'data': {'heartbeat': 'pong'}}))
                        elif msg['type'] == 'close':
                            print(f"客户端收到服务端结束信号，训练完成")
                            break
                        elif msg['type'] == 'change_algorithm':
                            print(f"客户端收到服务端算法切换信号，切换算法")
                            # 重置模型参数
                            client_model = initialize_model(device, train_dataset)
                    except websockets.exceptions.ConnectionClosedError as error:
                        print(f"客户端连接断开，正在重连... {error}")
                        break
                    except Exception as e:
                        print(f"客户端处理消息时发生错误: {e}")
                        break
                await ws.close()
                await heartbeat_task
        except (websockets.exceptions.ConnectionClosedError, ConnectionClosed) as error:
            print(f"客户端连接断开，正在重连... {error}")
            time.sleep(1)
        except Exception as e:
            print(f"客户端发生其他异常: {e}")


def run_client():
    asyncio.run(client())


if __name__ == "__main__":
    try:
        # with ThreadPoolExecutor(max_workers=25) as executor:
        #     for _ in range(25):
        #         executor.submit(run_client)
        run_client()
    except KeyboardInterrupt:
        print('客户端手动关闭')