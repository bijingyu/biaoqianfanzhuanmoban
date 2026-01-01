import torch
import websockets
import websockets.exceptions
# from websockets.exceptions import ConnectionClosed
import asyncio
# import time
import json
import os
from src.model.LSTM import CustomLSTM, LSTMTrainer
from src.dataset.TWSA.loadData import DataProcessor
import random

current_dir = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

table_map = {0: 'GRD-CRS', 1: 'GRD-DFZ', 2: 'GRD-JPL',
             3: 'JPL'}


def init_client():
    print("客户端模型创建完成...")


async def send_select(ws):
    select_msg = {
        'type': 'select',
        'data': 'select'
    }
    await ws.send(json.dumps(select_msg))


async def send_heartbeat(ws):
    heartbeat_msg = {
        'type': 'heartbeat',
    }
    await ws.send(json.dumps(heartbeat_msg))


class AsyncClient:
    def __init__(self, uri):
        self.uri = uri
        # self.max_retry_times = 10
        self.mode = random.randint(0, 3)
        self.dataset = DataProcessor(table_map[self.mode])
        self.dataloader = self.dataset.get_data_loader()
        sample_X, sample_y = next(iter(self.dataloader))
        self.client_model = CustomLSTM(sample_X.shape[2], sample_y.shape[1])
        self.trainer = LSTMTrainer(self.client_model, self.dataset.scaler_y)
        self.id = None
        # self.is_finish = False

    # 客户端心跳
    async def client_train(self, ws):
        #     加载全局模型
        print('获取全局模型')
        server_params_path = os.path.normpath(
            os.path.join(current_dir, '..', 'server', 'server_weight', 'server_model.pth')
        )
        server_params = torch.load(server_params_path,  map_location=device, weights_only=True)
        self.client_model.load_state_dict(server_params)

        self.trainer.train(self.dataloader, self.id)
        print('本地训练完成，传递参数')
        #     提示服务端完成训练
        await ws.send(json.dumps({
            'type': 'local_model'}))

    async def main(self):
        while True:
            # try:
            async with websockets.connect(self.uri) as ws:
                print("客户端连接成功")
                init_client()  # 初始化客户端

                while True:
                    # try:
                    message = await ws.recv()
                    msg = json.loads(message)
                    if msg['type'] == 'aggregated_model':
                        print("收到聚合模型， 开启下一次本地训练")
                        await self.client_train(ws)

                    elif msg['type'] == 'broadcast':
                        print(f"收到服务器全局模型, 开始训练本地模型")
                        data = msg['data']
                        self.id = data['id']
                        await self.client_train(ws)

                    elif msg['type'] == 'heartbeat':
                        await send_heartbeat(ws)
                    elif msg['type'] == 'close':
                        print("收到服务端结束信号，训练完成")
                        break

                # except websockets.exceptions.ConnectionClosedError as error:
                #     print(f"连接断开 {error}")
                #     return

                # except Exception as e:
                #     print(f"处理消息时发生错误: {e}")
                #     return
        # except websockets.exceptions.ConnectionClosedError as error:
        #     print(f"连接断开{error}")
        #     time.sleep(1)
        # except ConnectionClosed as e:
        #     print(f"无法连接到服务器: {e}")
        # except Exception as e:
        #     print(f"发生其他异常: {e}")


async def run_client():
    client = AsyncClient("ws://localhost:7001")
    await client.main()


async def run_multiple_clients():
    task = [asyncio.create_task(run_client()) for _ in range(5)]
    await asyncio.gather(*task)


if __name__ == "__main__":
    try:
        asyncio.run(run_multiple_clients())
    except KeyboardInterrupt:
        print('客户端手动关闭')
