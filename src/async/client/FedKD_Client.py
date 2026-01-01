import random

import websockets
import websockets.exceptions
import asyncio

import time
import json
import os

from src.model.function.train import TrainModel
from src.model.function.active_select import get_information
from src.model.CNN import TeacherMNIST
from src.utils.file_save_load import safe_save
from src.config import *
from src.loss.distillation import Teacher2StudentLoss
from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import GetDataLoader
from src.dataset.MNIST.GetData import get_data_all_label

current_dir = os.path.dirname(os.path.abspath(__file__))
server_logit_path = os.path.normpath(os.path.join(current_dir, '..', 'server', 'server_weight', 'soft_label.pth'))
server_weight_path = os.path.normpath(os.path.join(current_dir, '..', 'server', 'server_weight', 'server_model.pth'))


def save_data(data, mode, client_id):
    path = os.path.normpath(
        os.path.join(current_dir, '..', 'client', f'{mode}', 'distillation', f'{client_id}.pth'))
    safe_save(data, path)


class AsyncClient:
    def __init__(self, uri):
        self.uri = uri
        self.model = TeacherMNIST.to(DEVICE)
        self.criterion = Teacher2StudentLoss(reduction='mean')
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=LEARN_RATE)
        self.dataset = None
        self.test_dataset = None
        self.test_dataloader = None
        self.targets = None
        self.id = None

    def init_client(self):
        global_data = GetGlobalDataset('mnist')
        self.dataset = get_data_all_label(global_data, 200)
        self.targets = self.dataset.targets

        print('获取动态数据集')

    # 客户端心跳
    async def client_train(self, ws):
        start_time = time.time()
        # 保存硬标签
        save_data(self.targets, 'hard_logit', self.id)

        train_dataloader = GetDataLoader(random.uniform(0, 1), self.dataset, IMAGE_PRE_CLIENT)
        params = TrainModel(model=self.model,
                            data_loader=train_dataloader,
                            epochs=EPOCH,
                            criterion=self.criterion,
                            optimizer=self.optimizer)

        save_data(params, 'server_weight', self.id)

        # _, _, logit = TestModel(model=self.model, test_loader=train_dataloader)
        logit, _, _ = get_information(student_dataset=self.dataset,
                                      models=self.model)
        save_data(logit, 'soft_logit', self.id)

        await ws.send(json.dumps({
            'type': 'local_model',
            'data': {
                'start_time': start_time
            }
        }))

    async def main(self):
        while True:
            # try:
            async with websockets.connect(self.uri) as ws:
                print("客户端连接成功")
                self.init_client()  # 初始化客户端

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
                        heartbeat_msg = {'type': 'heartbeat', }
                        await ws.send(json.dumps(heartbeat_msg))

                    elif msg['type'] == 'close':
                        print("收到服务端结束信号，训练完成")
                        break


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
