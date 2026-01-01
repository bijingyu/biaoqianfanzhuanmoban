import json
import time
import torch
import websockets
import websockets.exceptions
import asyncio
import matplotlib.pyplot as plt
import numpy as np
from src.model.LSTM import CustomLSTM, FedAvg
from src.dataset.TWSA.loadData import DataProcessor

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

shutdown_event = asyncio.Event()  # 服务器关闭事件

'''
    异步联邦学习流程
    1. 客户端连接
    2. 广播全局模型
    3. 客户端异步训练
    4. 异步收集客户端训练参数
    5. 异步客户端聚合
    6. 更新客户端模型
    7. 客户端模型收敛，断开连接
'''


class AsyncServer:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.server = None
        self.clients = []  # 客户端列表
        self.client_number = 0
        self.disconnect_client = []  # 记录断开连接的客户端的id
        self.dataset = None
        self.dataloader = None
        self.server_model = None
        self.init_global_model()
        self.id = []
        self.aggregated_buffer = []  # 聚合缓冲列表
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def init_global_model(self):
        self.dataset = DataProcessor('JPL')
        self.dataloader = self.dataset.get_data_loader()
        sample_X, sample_y = next(iter(self.dataloader))
        self.server_model = CustomLSTM(sample_X.shape[2], sample_y.shape[1])
        torch.save(self.server_model.state_dict(), 'weight/server_model.pth')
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
            'data': {
                'id': client_id
            }
        }))

        # try:
        async for message in ws:
            msg = json.loads(message)
            index = np.where(self.id == client_id)[0]
            if msg['type'] == 'local_model':
                print(f"收到来自客户端 {client_id} 的训练模型, 结合模型参数")
                self.aggregated_buffer.append(int(client_id))
                print(self.aggregated_buffer)
                # buffer_where = np.where(self.aggregated_buffer == 1)[0]
                if len(self.aggregated_buffer) == 5 or (5 >= self.client_number == len(self.aggregated_buffer)):
                    aggregated_model = FedAvg(self.aggregated_buffer)
                    self.server_model.load_state_dict(aggregated_model),
                    torch.save(self.server_model.state_dict(), 'weight/server_model.pth')
                    self.aggregated_buffer = []

                await ws.send(json.dumps({
                    'type': 'aggregated_model',
                }))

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

        # except websockets.exceptions.ConnectionClosed:
        #     print(f"客户端 {client_id} 已经断开连接.")
        #     index = np.where(self.id == client_id)[0][0]
        #     self.id = np.delete(self.id, index)  # 删除已断开连接的客户端ID
        # except Exception as e:
        #     print(f"处理客户端 {client_id} 消息时发生错误: {e}")

    async def main(self):
        self.server = await websockets.serve(self.server_handler, self.host, self.port)

        print(f"服务器启动在 '{self.host}':{self.port}")
        # await asyncio.sleep(10)
        # print("时间到, 对向量初始化,启动联邦学习")
        # await asyncio.create_task(self.broadcast())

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
