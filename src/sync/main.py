from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed

from src.config import *
from src.utils.active_learn import Selector
from src.utils.active_learn import DeviceManager

from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import get_data_all_label
from src.dataset.MNIST.GetData import GetDataLoader
from src.dataset.MNIST.GetData import data_augmentation

from src.model.Dense import Dense
from src.model.function.train import TrainModel
from src.model.function.evaluation import evaluate
from src.model.function.aggregate import AggregateModel

import random
import numpy as np
import os

ALG = 'FedAvg_all'

# all_dataset = GetGlobalDataset('mnist')
#
# global_train_dataset = [GetDynamicDataset(all_dataset.get_train_dataset(), ANGLE_ARR[cluster].item(), cluster=cluster)
#                         for cluster in range(CLUSTER)]

global_dataset = GetGlobalDataset("mnist")
train_dataset = global_dataset.get_train_dataset()
test_dataset = global_dataset.get_test_dataset()


def create_zeta_map():
    client_zeta_map = np.zeros((1, NUM_CLIENT))
    zeta_index = random.sample(range(NUM_CLIENT), int(NUM_CLIENT * ZETA))
    for i in zeta_index:
        client_zeta_map[0, i] = 1
    return client_zeta_map


class Client:
    def __init__(self, zeta):
        self.zeta = zeta
        self.rotate_angle = random.randint(0, 3)
        self.train_dataloader = None
        self.model = Dense()
        self.criterion = torch.nn.CrossEntropyLoss(reduction='mean')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.selected_cluster = 0
        self.loss_list = []

    def local_train(self):
        if ALG in ['FedAvg_all', 'FedAvg_random']:
            cluster_train_dataset = get_data_all_label(train_dataset, IMAGE_PRE_CLIENT)
            cluster_train_dataset = data_augmentation(cluster_train_dataset, ANGLE_ARR[self.selected_cluster].item())
            self.train_dataloader = GetDataLoader(cluster_train_dataset, shuffle=True, batch_size=500, drop_last=False)

        params, _, _ = TrainModel(model=self.model,
                                  epochs=10,
                                  optimizer=self.optimizer,
                                  data_loader=self.train_dataloader,
                                  criterion=self.criterion)
        self.model.load_state_dict(params)

    def _evaluate_cluster(self, global_model, cluster, train_loader):
        self.model.load_state_dict(global_model.state_dict())
        acc, loss = evaluate(model=global_model,
                             test_loader=train_loader,
                             train_dataloader=train_loader)
        return cluster, loss, acc

    def select_cluster(self, global_models):
        if ALG not in ['FedAvg_all', 'FedAvg_random']:
            cluster_train_dataset = get_data_all_label(train_dataset, IMAGE_PRE_CLIENT)
            cluster_train_dataset = data_augmentation(cluster_train_dataset, ANGLE_ARR[self.selected_cluster].item())
            self.train_dataloader = GetDataLoader(cluster_train_dataset, shuffle=True, batch_size=500, drop_last=False)

        origin_params = self.model.state_dict()
        results = []
        max_workers = min(CLUSTER, os.cpu_count())

        # 使用线程池并行评估集群
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    self._evaluate_cluster,
                    global_models[cluster],
                    cluster,
                    self.train_dataloader
                )
                for cluster in range(CLUSTER)
            ]

            # 添加进度提示
            completed = 0
            total = CLUSTER
            for future in as_completed(futures):
                cluster, loss, accuracy = future.result()
                results.append((cluster, loss, accuracy))
                completed += 1
                print(f"集群评估进度: {completed}/{total} ({completed / total * 100:.1f}%)")

        # 找到最佳集群
        best_cluster = min(results, key=lambda x: x[1])[0]
        self.selected_cluster = best_cluster
        self.model.load_state_dict(origin_params)

        # 打印结果
        print(
            f'该客户端所属集群: {int(self.selected_cluster) + 1}, '
            f'精度：{results[best_cluster][2]:.1f}%, '
            f'损失：{results[best_cluster][1]:.4f}'
        )


class Server:
    def __init__(self):
        self.zeta_map = create_zeta_map()
        self.clients = []
        self.global_models = None
        self.test_dataloader = None
        self.acc_lists = None
        self.loss_lists = None

    def init_global_model(self):
        self.global_models = []
        self.test_dataloader = []
        for i in range(CLUSTER):
            cluster_test_dataset = get_data_all_label(test_dataset, 200)
            cluster_test_dataset = data_augmentation(cluster_test_dataset, ANGLE_ARR[i].item())
            test_loader = GetDataLoader(cluster_test_dataset, shuffle=True, batch_size=500, drop_last=False)
            model = Dense()
            model_params, _, _ = TrainModel(model=model,
                                            optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
                                            data_loader=test_loader,
                                            criterion=torch.nn.CrossEntropyLoss(reduction='mean'),
                                            epochs=1)
            cpu_params = {k: v.cpu() for k, v in model_params.items()}
            model.load_state_dict(cpu_params)
            self.global_models.append(model)
            self.test_dataloader.append(test_loader)
            print(f'集群{i + 1} 全局模型初始化完成')

    def test_models(self, Round):
        if ALG not in ['FedAvg_all', 'FedAvg_random']:
            for cluster in range(CLUSTER):
                acc, loss = evaluate(model=self.global_models[cluster],
                                     test_loader=self.test_dataloader[cluster],
                                     train_dataloader=self.test_dataloader[cluster])
                print(f"测试集上的精度 (集群 {cluster + 1}): {(acc * 100):>0.1f}%, 损失: {loss:>8f}")
                self.acc_lists[cluster, Round] = acc * 100
                self.loss_lists[cluster, Round] = loss
        else:
            acc, loss = evaluate(model=self.global_models,
                                 test_loader=self.test_dataloader,
                                 train_dataloader=self.test_dataloader)

            print(f"测试集上的精度: {(acc * 100):>0.1f}%, 损失: {loss:>8f}")
            self.acc_lists.append(acc * 100)
            self.loss_lists.append(loss)

    def train(self):
        # 初始化客户端模型
        if ALG in ['FedAvg_all', 'FedAvg_random']:
            self.global_models = Dense()
            cluster_test_dataset = get_data_all_label(test_dataset, 200)
            cluster_test_dataset = data_augmentation(cluster_test_dataset, 0)
            self.test_dataloader = GetDataLoader(cluster_test_dataset, shuffle=True, batch_size=500, drop_last=False)
            self.loss_lists = []
            self.acc_lists = []
            print("初始化全局模型")
        else:
            self.init_global_model()
            self.acc_lists = np.zeros((CLUSTER, ROUND))
            self.loss_lists = np.zeros((CLUSTER, ROUND))

        print("初始化服务端")
        self.clients = [Client(self.zeta_map[0, index]) for index in range(NUM_CLIENT)]

        selector = Selector(ALG, self.global_models)
        max_workers = min(os.cpu_count() * 4, NUM_CLIENT)  # 限制最大线程数为CPU核心数的4倍

        for Round in range(ROUND):
            print(f"启动 {ALG} 算法的第{Round + 1}轮联邦学习")

            # 客户端选择集群
            if ALG not in ['FedAvg_all', 'FedAvg_random']:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(client.select_cluster, self.global_models) for client in self.clients]
                    for future in futures:
                        future.result()
                    executor.shutdown(wait=True)

            # 收集所有需要训练的客户端
            selected_clients = selector.start_select(clients=self.clients)

            device_manager = DeviceManager()
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {}
                for client in selected_clients:
                    futures[executor.submit(client.local_train)] = client

                # 添加进度监控和异常处理
                completed = 0
                total = len(selected_clients)

                for future in as_completed(futures):
                    client = futures[future]
                    device = device_manager.get_client_device(client)
                    try:
                        future.result()
                        completed += 1
                        print(f"客户端训练进度: {completed}/{total} ({completed / total * 100:.1f}%)")

                        # 监控资源使用情况
                        if torch.cuda.is_available():
                            mem_used = torch.cuda.memory_allocated(device) / 1e9
                            mem_total = torch.cuda.get_device_properties(device).total_memory / 1e9
                            print(f"GPU {device} 内存使用: {mem_used:.2f}/{mem_total:.2f} GB")

                        # 释放设备资源
                        device_manager.release_device(device)

                    except Exception as e:
                        print(f"客户端 {client} 训练失败: {str(e)}")
                        # 清理GPU内存并释放设备
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        device_manager.release_device(device)

            print(f"第{Round + 1}轮联邦聚合全局模型")
            if ALG not in ['FedAvg_all', 'FedAvg_random']:
                for cluster in range(CLUSTER):
                    target_clients = [c for c in selected_clients if c.selected_cluster == cluster]
                    if not target_clients:
                        print("没有客户端参与聚合，跳过该集群")
                        continue
                    aggregated_params = AggregateModel(clients=target_clients,
                                                       model=self.global_models[cluster])
                    self.global_models[cluster].load_state_dict(aggregated_params)

                    for client in self.clients:
                        if client.selected_cluster == cluster:
                            client.model_params = self.global_models[cluster].state_dict()
            else:
                aggregated_params = AggregateModel(clients=selected_clients,
                                                   model=self.global_models)
                self.global_models.load_state_dict(aggregated_params)

                for client in self.clients:
                    client.model_params = self.global_models.state_dict()
            # 测试模型
            print(f"第{Round + 1}轮联邦学习测试模型")
            self.test_models(round)

        print(f'{ALG} 算法训练结束， 数据写入文件')
        # write_result(self.loss_lists, self.acc_lists, ALG, f'{NUM_CLIENT}_{RHO}_{LEARN_RATE}.json')


# 主函数
if __name__ == '__main__':
    # multiprocessing.set_start_method('spawn')
    try:
        server = Server()
        server.train()
    except KeyboardInterrupt:
        print("训练被手动中断")
