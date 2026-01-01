import asyncio
import time
import websockets
# from websockets.exceptions import ConnectionClosed
import torch
import json
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.optim as optim


# 模型参数序列化/反序列化
def model_to_json(model):
    return json.dumps({k: v.tolist() for k, v in model.state_dict().items()})


def json_to_model(json_data, model):
    state_dict = {k: torch.tensor(v) for k, v in json_data.items()}
    model.load_state_dict(state_dict)
    return model


heartbeat_interval = 5  # 心跳间隔（秒）
client_timeout = 60  # 客户端超时时间（秒）
base_url_path = 'localhost'
base_url_port = 8765  # 端口
clients = []  # 使用列表存储客户端信息
connected_clients = []
federated_round = 0  # 当前联邦学习轮次
target_loss = 0.01  # 目标损失值
global_model = {}  # 全局模型参数


def create_simple_model():
    return nn.Sequential(
        nn.Linear(10, 1)
    )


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


# 初始化全局模型（假设全局模型结构与客户端相同）
def init_global_model():
    model = create_simple_model()
    data = torch.randn(1000, 10)  # 生成1000个样本，每个样本10维
    labels = torch.randn(1000, 1)  # 生成1000个标签，每个标签1维
    dataset = create_simple_dataset(data, labels)  # 创建数据集
    global_model['model'] = model
    global_model['train_loader'] = DataLoader(dataset, batch_size=32, shuffle=True)
    global_model['test_loader'] = DataLoader(dataset, batch_size=32, shuffle=False)
    global_model['optimizer'] = optim.SGD(model.parameters(), lr=0.01)
    print('服务端模型初始化完成')


# 聚合客户端模型和梯度
async def server_aggregate_models_and_gradients(client_params, client_gradients, client_samples):
    avg_params = {key: torch.zeros_like(value) for key, value in client_params[0].state_dict().items()}
    avg_gradients = {key: torch.zeros_like(value) for key, value in client_gradients[0].items()}
    total_samples = sum(sample for sample in client_samples)
    client_weights = [sample / total_samples for sample in client_samples]

    # 对模型参数进行加权平均
    for i, params in enumerate(client_params):
        state_dict = params.state_dict()
        for key in state_dict:
            weighted_param = state_dict[key].clone().detach() * client_weights[i]
            avg_params[key] += weighted_param

    # 对梯度进行加权平均
    for i, gradients in enumerate(client_gradients):
        for key in gradients:
            weighted_gradient = gradients[key].clone().detach() * client_weights[i]
            avg_gradients[key] += weighted_gradient

    global_model['model'].load_state_dict(avg_params)
    print('模型和梯度聚合完成, 向客户端发送更新后的全局模型参数和梯度')

    # 计算全局模型在验证数据集上的损失值
    val_loss = 0.0
    criterion = nn.MSELoss()  # 损失函数
    with torch.no_grad():
        for data, target in global_model['train_loader']:
            output = global_model['model'](data)
            loss = criterion(output, target)
            val_loss += loss.item() * data.size(0)
    val_loss /= len(global_model['train_loader'].dataset)
    print(f'验证损失: {val_loss:.4f}')

    # 检查是否满足停止条件
    if val_loss < target_loss:
        print("达到目标损失值, 结束训练")
        for client_ws in clients:
            try:
                await client_ws['ws'].send(json.dumps({'type': 'close'}))
            except websockets.exceptions.ConnectionClosed:
                print(f"客户端 {client_ws['client_id']} 已经断开连接.")
        return False

    # 向客户端发送更新后的全局模型参数和梯度
    for client_ws in clients:
        try:
            update_msg = {
                'type': 'update',
                'data': {
                    'params': model_to_json(global_model['model']),
                    'gradients': {k: v.tolist() for k, v in avg_gradients.items()}
                }
            }
            await client_ws['ws'].send(json.dumps(update_msg))
        except websockets.exceptions.ConnectionClosed:
            print(f"客户端 {client_ws['client_id']} 已经断开连接.")

    return True


# 联邦学习轮次
async def server_federated_learning_round():
    global federated_round
    federated_round += 1
    print(f"开始第 {federated_round} 轮联邦学习")
    client_params = []
    client_gradients = []
    client_samples = []
    for client in clients:
        if client['params'] is not None and client['gradients'] is not None:
            client_params.append(client['params'])
            client_gradients.append((client['gradients']))
            client_samples.append(client['samples'])
    if client_params:
        print('联邦学习, 开始聚合客户端模型和梯度')
        is_continue = await server_aggregate_models_and_gradients(client_params, client_gradients, client_samples)
        return is_continue
    return True


# 更新客户端列表内容
def update_client(key, target_value, new_data):
    for client in clients:
        if client.get(key) == target_value:
            client.update(new_data)


# 查找客户端列表某个客户端的某个值
def find_clients_value(find_key, find_value, target_key):
    for client in clients:
        if client.get(find_key) == find_value:
            return client.get(target_key)


# 删除客户端列表某个客户端：
def remove_client(find_key, find_value):
    global clients
    clients = [client for client in clients if client.get(find_key) != find_value]


# 删除连接列表
def remove_connected(ws):
    global connected_clients
    connected_clients = [client_ws for client_ws in connected_clients if client_ws != ws]


# 心跳检测
async def heartbeat_check():
    while True:
        await asyncio.sleep(heartbeat_interval)

        # 找断开连接的用户
        disconnected_clients = []
        for client in clients:
            client_id = client.get('id')
            if not client_id:
                continue
            if time.time() - client['last_active'] > client_timeout:
                disconnected_clients.append(client_id)

        # 不活动断开
        for client_id in disconnected_clients:
            print(f"客户端 {client_id} 已经断开连接.")
            remove_client('id', client_id)
            client_ws = find_clients_value('id', client_id, 'ws')
            remove_connected(client_ws)

        # 主动断开
        for client in clients:
            try:
                await client['ws'].send(json.dumps({'type': 'heartbeat'}))
            except websockets.exceptions.ConnectionClosed:
                print(f"客户端 {client['id']} 已经断开连接.")
                remove_client('id', client['id'])
                client_ws = find_clients_value('id', client['id'], 'ws')
                remove_connected(client_ws)


# WebSocket处理函数
async def echo(ws):
    connected_clients.append(ws)
    print('有新客户端连接')
    try:
        async for message in ws:
            msg = json.loads(message)
            # 客户端初始化
            if msg['type'] == 'init':
                client_id = msg.get('client_id')
                if not client_id:
                    print("客户端未提供client_id, 断开连接.")
                    break

                if find_clients_value('id', client_id, 'id'):
                    print(f"客户端 {client_id} 已存在, 不重复添加.")
                    break

                clients.append(
                    {'ws': ws, 'id': client_id, 'last_active': time.time(), 'params': None, 'gradients': None,
                     'samples': 0})

                print(f'收到来自客户端 {client_id} 的初始化请求. 发送全局模型')
                await ws.send(json.dumps({'type': 'init', 'data': model_to_json(global_model['model'])}))
            # 更新客户端模型和梯度
            elif msg['type'] == 'update':
                client_id = msg.get('client_id')
                if not client_id or not find_clients_value('id', client_id, 'id'):
                    print(f"无效的客户端 {client_id}, 忽略更新请求.")
                    continue

                client_params = json_to_model(msg['data']['params'], global_model['model'])
                client_gradients = {k: torch.tensor(v) for k, v in msg['data']['gradients'].items()}
                new_data = {'last_active': time.time(), 'params': client_params, 'gradients': client_gradients,
                            'samples': msg['data']['samples']}
                update_client('id', client_id, new_data)
                print(f'收到来自客户端 {client_id} 的本地模型参数和梯度, 开始进入服务端学习轮次')

                if len(connected_clients) == len(clients):
                    print(f'连接数量：{len(connected_clients)}, 已记录客户端数量：{len(clients)}')
                    if await server_federated_learning_round():
                        print(f"第 {federated_round} 轮联邦学习完成")
                    else:
                        print("联邦学习结束")
                        break
                elif len(clients) == 0:
                    print('所有客户端已经断开连接')
                    break
                else:
                    print(f'连接数量：{len(connected_clients)}, 已记录客户端数量：{len(clients)}')
                    print('连接数量和客户端数量不同， 无法进入联邦学习')

            # 心跳响应
            elif msg['type'] == 'heartbeat':

                client_id = msg.get('client_id')
                if not client_id or not find_clients_value('id', client_id, 'id'):
                    print(f"无效的客户端 {client_id}, 忽略心跳请求.")
                    continue
                update_client('id', client_id, {'last_active': time.time()})
                continue  # 处理心跳消息

    except websockets.exceptions.ConnectionClosed:
        client_id = find_clients_value('ws', ws, 'id')
        if client_id:
            print(f"客户端 {client_id} 已经断开连接.")
            remove_client('id', client_id)
            connected_clients.remove(ws)
    except Exception as e:
        print(f"处理客户端消息时发生错误: {e}")
        return


async def main():
    init_global_model()
    start_server = await websockets.serve(echo, base_url_path, base_url_port)
    await asyncio.create_task(heartbeat_check())  # 启动心跳检测任务
    print(f"服务器启动在 {base_url_path}:{base_url_port}")
    await start_server.wait_closed()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('服务器手动关闭')
