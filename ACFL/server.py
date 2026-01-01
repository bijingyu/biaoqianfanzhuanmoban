import json
import time
import numpy as np
import websockets
import websockets.exceptions
import asyncio
import random
import src.config as cf
import torch
from model import Network
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
clients = []  # 连接的客户端
client_map = np.zeros((1, 3))  # 0 估计分区 1 活动度量 2 是否被服务端选择
cluster_models = []  # 全局模型
model_params = []  # 全局模型参数
federated_round = 0  # 当前训练轮次
FedAvg_acc_list = []  # 精度记录
IFCA_acc_list = []
ACFL_acc_list = []
shutdown_event = asyncio.Event()  # 服务器关闭事件
current_algorithm = 2
algorithm_list = ['FedAvg', 'IFCA', 'MNIST']
heartbeat_interval = 10  # 心跳间隔时间（秒）
client_timeout = 30  # 客户端超时时间（秒）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
need_receive_clients = 0


def get_test_data():
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    test_dataset = datasets.ImageFolder(root='./mnist_images/test', transform=transform)
    return DataLoader(test_dataset, batch_size=32, shuffle=False)


def init_global_models():
    if current_algorithm != 0:
        for _ in range(cf.fl_config['cluster']):
            model = Network().to(device)
            cluster_models.append(model)
            model_params.append(model.state_dict())
    else:
        model = Network().to(device)
        cluster_models.append(model)
        model_params.append(model.state_dict())
    print('全局模型初始化完成')


async def start_cluster_select(ws):
    # 将模型参数转换为可以序列化的格式
    serializable_model_params = [
        {k: v.cpu().numpy().tolist() if isinstance(v, torch.Tensor) else int(v) for k, v in model.items()}
        for model in model_params
    ]

    send_data = {'current_algorithm': current_algorithm}

    if current_algorithm != 0:
        send_data['global_models'] = serializable_model_params
    else:
        send_data['global_model'] = serializable_model_params[0]

    send_msg = {
        'type': 'cluster_select',
        'data': send_data
    }
    try:
        await ws.send(json.dumps(send_msg))
        print(f"消息成功发送到客户端: {ws}")
    except Exception as e:
        print(f"消息发送失败到客户端: {ws}, 错误: {e}")


async def send_cluster_select(ws):
    await start_cluster_select(ws)


async def send_global_model(index):
    target_global_model = cluster_models[int(client_map[index][0])]
    target_client = clients[index]
    # 将模型参数转换为可以序列化的格式
    serializable_model_params = {k: v.cpu().numpy().tolist() if isinstance(v, torch.Tensor) else int(v) for k, v in
                                 target_global_model.state_dict().items()}

    send_msg = {
        'type': 'train_local_model',
        'data': {
            'global_model': serializable_model_params,
        }
    }
    await target_client['ws'].send(json.dumps(send_msg))


async def change_algorithm(ws):
    send_msg = {
        'type': 'change_algorithm',
        'data': {
            'algorithm': algorithm_list[current_algorithm],
        }
    }
    await ws.send(json.dumps(send_msg))


async def start_train():
    global federated_round, client_map, current_algorithm, need_receive_clients
    print(f"启动{algorithm_list[current_algorithm]}算法的第{federated_round + 1}轮联邦学习")
    client_map = np.zeros((len(clients), 3))
    print(f"当前客户端数量: {len(clients)}")

    # 并发发送集群选择消息
    if current_algorithm != 0:
        tasks = [asyncio.create_task(send_cluster_select(client['ws'])) for client in clients]
        await asyncio.gather(*tasks)
        need_receive_clients = len(clients)


def select_clients(strategy='FedAvg'):
    print('开始客户端选择')

    if (strategy == 'FedAvg'):
        # FedAvg 算法：全局随机选择客户端
        sample_size = max(1, round(len(clients) * cf.fl_config['rho']))
        target_client = random.sample(range(len(clients)), sample_size)
        client_map[target_client, 2] = 1
        print(f'FedAvg 算法随机选择 {sample_size} 个客户端')

    elif (strategy in ['IFCA', 'MNIST']):
        # IFCA 和 MNIST 算法：在每个集群中选择客户端
        for cluster in range(cf.fl_config['cluster']):
            indices = np.where(client_map[:, 0] == cluster)[0]
            if (len(indices) == 0):
                continue  # 如果当前集群没有客户端，跳过

            if (strategy == 'IFCA'):
                # IFCA 算法：在当前集群中随机选择客户端
                sample_size = max(1, round(len(indices) * cf.fl_config['rho']))
                target_clients = random.sample(list(indices), sample_size)
                client_map[target_clients, 2] = 1
                print(f'集群 {cluster} 中选择 {len(target_clients)} 个客户端')
            elif (strategy == 'MNIST'):
                # MNIST 算法：根据活跃度选择客户端
                sorted_indices = np.argsort(client_map[indices, 1])  # 按活跃度排序
                sample_size = max(1, round(len(sorted_indices) * cf.fl_config['rho']))
                target_clients = indices[sorted_indices[:sample_size]]  # 选择活跃度最高的客户端
                client_map[target_clients, 2] = 1
                print(f'集群 {cluster} 中选择 {len(target_clients)} 个客户端')

    else:
        raise ValueError(f"未知的策略: {strategy}")

    print('客户端选择完成')


async def aggregate_models():
    if (current_algorithm != 0):
        # 非 FedAvg 算法：对每个集群分别聚合
        for cluster in range(cf.fl_config['cluster']):
            avg_params = {key: torch.zeros_like(value) for key, value in model_params[cluster].items()}

            indices = np.where((client_map[:, 0] == cluster) & (client_map[:, 2] == 1))[0]
            if (len(indices) > 0):
                target_params = [clients[index]['params'] for index in indices if clients[index]['params'] is not None]
                client_count = len(target_params)

                for params in target_params:
                    for key in params:
                        avg_params[key] += params[key].clone().detach()

                if (client_count > 0):
                    for key in avg_params:
                        avg_params[key] /= client_count

                cluster_models[cluster].load_state_dict(avg_params)
                model_params[cluster] = avg_params
    else:
        # FedAvg 算法：对所有客户端进行平均
        avg_params = {key: torch.zeros_like(value) for key, value in model_params[0].items()}

        target_params = [client['params'] for client in clients if client['params'] is not None]
        client_count = len(target_params)

        for params in target_params:
            for key in params:
                avg_params[key] += params[key].clone().detach()

        if (client_count > 0):
            for key in avg_params:
                avg_params[key] /= client_count

        cluster_models[0].load_state_dict(avg_params)
        model_params[0] = avg_params

    print('模型聚合完成')


def test_model(model, test_loader, device):
    model.eval()
    correct_predictions = 0

    with torch.no_grad():  # 禁用梯度计算
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            predict = output.argmax(1)
            correct_predictions += (predict == y).sum().item()

    accuracy = correct_predictions / len(test_loader.dataset)
    return accuracy


async def test_models():
    global federated_round, global_models, current_algorithm
    test_loader = get_test_data()
    avg_accuracy = 0.0

    if (current_algorithm == 0):
        # 测试 FedAvg 算法
        accuracy = test_model(cluster_models[0], test_loader, device)
        FedAvg_acc_list.append(accuracy)
        print(f"FedAvg 算法 第 {federated_round + 1} 轮训练, 测试精度为 {accuracy:.4f}")
    else:
        # 测试 IFCA 或 MNIST 算法
        for cluster in range(cf.fl_config['cluster']):
            accuracy = test_model(cluster_models[cluster], test_loader, device)
            avg_accuracy += accuracy

        avg_accuracy /= cf.fl_config['cluster']  # 计算平均准确率

        if (current_algorithm == 1):
            IFCA_acc_list.append(avg_accuracy)
        elif (current_algorithm == 2):
            ACFL_acc_list.append(avg_accuracy)

        print(
            f"完成 {algorithm_list[current_algorithm]} 算法 第 {federated_round + 1} 轮训练, "
            f"测试精度为 {avg_accuracy:.4f}"
        )

    federated_round += 1
        # 清空客户端参数
    for client in clients:
        client['params'] = None

    # 检查是否完成所有算法的训练
    if federated_round >= cf.fl_config['round']:
        current_algorithm += 1
        federated_round = 0
        tasks = [asyncio.create_task(change_algorithm(client['ws'])) for client in clients]
        await asyncio.gather(*tasks)
        init_global_models()

    # 检查是否所有算法训练完成
    if current_algorithm == len(algorithm_list):
        print('训练结束')
        tasks = [asyncio.create_task(client['ws'].close()) for client in clients]
        await asyncio.gather(*tasks)
        shutdown_event.set()

        # 绘制精度曲线
        # plt.plot(range(1, cf.fl_config['round'] + 1), FedAvg_acc_list, label='FedAvg', color='blue')
        # plt.plot(range(1, cf.fl_config['round'] + 1), IFCA_acc_list, label='IFCA', color='red')
        plt.plot(range(1, cf.fl_config['round'] + 1), ACFL_acc_list, label='MNIST', color='green')
        plt.xlabel('轮次')
        plt.ylabel('精度')
        plt.title('精度变化')
        plt.grid(True)
        plt.legend()
        plt.show()
        return

    # 递归调用，开始下一轮训练
    await start_train()


async def server_handler(ws):
    global need_receive_clients, client_map
    print('有客户端连接, 对该用户初始化')
    client_id = f"client_{int(time.time())}_{random.randint(1000, 9999)}"
    clients.append({
        'ws': ws,
        'id': client_id,
        'params': None,
        'last_active': time.time()  # 记录客户端的最后活动时间
    })

    print(f"客户端 {client_id} 连接成功")
    await ws.send(json.dumps({'type': 'heartbeat', 'data': {'heartbeat': 'ping'}}))
    try:
        async for message in ws:
            msg = json.loads(message)
            index = next((index for index, client in enumerate(clients) if client['id'] == client_id), None)
            if (index is not None):
                if (msg['type'] == 'selected_cluster'):
                    print('收到客户端集群估计信息')
                    client_map[index, 0] = msg['data']['selected_cluster']
                    client_map[index, 1] = msg['data']['active_metric']
                    print(client_map)
                    need_receive_clients -= 1
                    if (need_receive_clients == 0):
                        print('接收到所有客户端的集群估计信息， 开始对客户端进行聚类选择')
                        select_clients(algorithm_list[current_algorithm])
                        target_indices = np.where(client_map[:, 2] == 1)[0]
                        tasks = [asyncio.create_task(send_global_model(index)) for index in target_indices]
                        await asyncio.gather(*tasks)
                        need_receive_clients = len(target_indices)

                elif (msg['type'] == 'local_train'):
                    print('收到客户端的本地参数')
                    # 反序列化参数
                    clients[index]['params'] = {k: torch.tensor(v).to(device) if isinstance(v, list) else int(v) for
                                                k, v in msg['data']['params'].items()}
                    print(f"客户端 {client_id} 参数更新成功")
                    need_receive_clients -= 1
                    if (need_receive_clients == 0):
                        print('接收到所有客户端的本地参数， 开始聚合')
                        await aggregate_models()
                        await test_models()
                elif (msg['type'] == 'heartbeat'):
                    clients[index]['last_active'] = time.time()  # 更新客户端的最后活动时间
                    await asyncio.sleep(0.5)
                    await ws.send(json.dumps({'type': 'heartbeat', 'data': {'heartbeat': 'ping'}}))
                elif (msg['type'] == 'test'):
                    print('test')
    except websockets.exceptions.ConnectionClosed:
        print(f"客户端 {client_id} 已经断开连接.")
        for client in clients:
            if (client['id'] == client_id):
                index = next((index for index, client in enumerate(clients) if client['id'] == client_id), None)
                print(client_map[index, 2])
                if client_map[index, 2] == 1.0:
                    need_receive_clients -= 1
                if (index is not None):
                    client_map = np.delete(client_map, index, axis=0)
                clients.remove(client)
                break
    except Exception as e:
        print(f"处理客户端消息时发生错误: {e}")
    finally:
        await ws.close()


async def heartbeat_check():
    while not shutdown_event.is_set():
        await asyncio.sleep(heartbeat_interval)
        current_time = time.time()
        for client in clients:
            if (current_time - client['last_active'] > client_timeout):
                print(f"客户端 {client['id']} 超时，断开连接")
                await client['ws'].close()
                clients.remove(client)
                index = next((index for index, client in enumerate(clients) if client['id'] == client['id']), None)
                if (index is not None):
                    client_map = np.delete(client_map, index, axis=0)


async def main():
    init_global_models()
    start_server = websockets.serve(server_handler, cf.ws_config['server_ip'], cf.ws_config['server_port'],
                                    max_size=2 ** 20 * 10)
    server = await start_server
    wait_time = cf.fl_config['first_wait_time']
    print(
        f"服务器启动在 {cf.ws_config['server_ip']}:{cf.ws_config['server_port']}, 并在{wait_time}秒后启动第一轮联邦学习.")
    await asyncio.sleep(wait_time)
    try:
        await asyncio.create_task(start_train())
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
    finally:
        await shutdown_event.wait()
        server.close()
        await server.wait_closed()
        tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('服务器手动关闭')