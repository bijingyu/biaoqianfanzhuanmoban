import json
import os.path
import time

import websockets
import websockets.exceptions
import asyncio

import matplotlib.pyplot as plt
import numpy as np

from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import get_data_all_label
from src.dataset.MNIST.GetData import GetDataLoader

from src.model.function.train import TrainModel
from src.model.function.aggregate import AggregateModel
from src.utils.file_save_load import safe_save
from src.config import *

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

shutdown_event = asyncio.Event()  # 服务器关闭事件
current_dir = os.path.dirname(os.path.abspath(__file__))

server_logit_path = os.path.normpath(os.path.join(current_dir, '..', 'server', 'server_weight', 'soft_label.pth'))
server_weight_path = os.path.normpath(os.path.join(current_dir, '..', 'server', 'server_weight', 'server_model.pth'))

global_dataset = GetGlobalDataset("mnist")
train_dataset = global_dataset.get_train_dataset()
test_dataset = global_dataset.get_test_dataset()


class AsyncServer:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.server = None
        self.clients = []  # 客户端列表
        self.client_number = 0
        self.disconnect_client = []  # 记录断开连接的客户端的id
        self.test_dataset = None  # 用于测试模型训练效果的数据集合
        self.test_dataloader = None
        self.server_model = TrainModel()
        self.init_global_model()
        self.id = []
        self.acc_list = []
        self.loss_list = []

    def init_global_model(self):
        global_test_data = GetGlobalDataset('mnist')
        self.test_dataset = get_data_all_label(global_test_data, 1000)
        self.test_dataloader = GetDataLoader(self.test_dataset, True, True, IMAGE_PRE_CLIENT)
        #  模型参数初始化
        for m in self.server_model.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, torch.nn.BatchNorm2d):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, 0, 0.01)
                torch.nn.init.constant_(m.bias, 0)

        print('服务端模型初始化完成')

    # websocket处理函数
    async def server_handler(self, ws):
        print('有客户端连接, 对该用户初始化')
        self.client_number += 1
        client_id = self.client_number
        self.clients.append({
            'ws': ws,  # websocket连接对象
            'id': client_id,  # 客户端唯一标识符ID
            'last_active': time.time(),  # 上次活跃时间
        })
        self.id = np.append(self.id, client_id)
        print(f"客户端 {client_id} 连接成功")

        # 已连接就广播全局模型参数
        await ws.send(json.dumps({
            'type': 'broadcast',
            'data': {'id': client_id}
        }))

        try:
            async for message in ws:
                msg = json.loads(message)
                index = int(np.where(self.id == client_id)[0])
                if msg['type'] == 'local_model':
                    print(f"收到来自客户端 {client_id} 的训练模型, 聚合客户端和全局知识")
                    start_time = msg['data']['start_time']
                    # self.aggregator.Async_params(self.server_model, client_id, start_time)
                    AggregateModel(self.server_model, client_id)

                    # 测试模型

                    test_loss, test_acc, logit = TestModel(self.server_model, self.test_dataloader)
                    self.acc_list.append(test_acc)
                    self.loss_list.append(test_loss)

                    safe_save(logit, server_logit_path)

                    self.clients[index]['last_active'] = time.time()
                    await ws.send(json.dumps({'type': 'aggregated_model'}))

                elif msg['type'] == 'train_finish':
                    print(f"客户端{client_id}训练完成断开连接")
                    self.disconnect_client.append(client_id)
                    self.id = np.delete(self.id, index)  # 删除已断开连接的客户端ID
                    await ws.close()

                elif msg['type'] == 'heartbeat':
                    print(f"接收到来自客户端 {client_id} 的心跳消息.")
                    self.clients[index]['last_active'] = time.time()
                    await ws.send(json.dumps({
                        'type': 'heartbeat',
                        'data': 'heartbeat'
                    }))

        except websockets.exceptions.ConnectionClosed:
            print(f"客户端 {client_id} 已经断开连接.")
            index = np.where(self.id == client_id)[0][0]
            self.id = np.delete(self.id, index)  # 删除已断开连接的客户端ID
        except Exception as e:
            print(f"处理客户端 {client_id} 消息时发生错误: {e}")

    async def main(self):
        self.server = await websockets.serve(self.server_handler, self.host, self.port)

        print(f"服务器启动在 '{self.host}':{self.port}")

        await shutdown_event.wait()  # 等待关闭事件
        self.server.close()  # 关闭服务器
        await self.server.wait_closed()
        tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]  # 取消所有任务
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == '__main__':
    try:
        server = AsyncServer('localhost', 7001)
        asyncio.run(server.main())
    except KeyboardInterrupt:
        print('服务器手动关闭')
