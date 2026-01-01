import torch.nn as nn
import torch

from src.model.CNN import TeacherMNIST
from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import get_data_all_label
from src.dataset.MNIST.GetData import DataDistributor
from src.dataset.MNIST.GetData import GetDataLoader
from src.model.function.train import TrainModel
from src.model.function.aggregate import AggregateModel
from src.model.function.evaluation import evaluate

global_dataset = GetGlobalDataset("mnist")
train_dataset = global_dataset.get_train_dataset()
test_dataset = global_dataset.get_test_dataset()


class Client:
    def __init__(self):
        self.model = TeacherMNIST()
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.dataloader = None

    def local_train(self):
        print(f"客户端开始本地训练")

        params, _, _ = TrainModel(model=self.model,
                                  epochs=10,
                                  optimizer=self.optimizer,
                                  data_loader=self.dataloader,
                                  criterion=self.criterion)

        self.model.load_state_dict(params)


class Server:
    def __init__(self):
        self.model = None
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        self.optimizer = None
        self.clients = []

        self.dataloader = None
        self.test_dataset = get_data_all_label(dataset=test_dataset, number=300)
        self.test_dataloader = GetDataLoader(self.test_dataset, shuffle=True)

        self.acc_lists = []

    def train(self):
        print(f"开始训练，服务器初始化")
        self.model = TeacherMNIST()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        DataDistribute = DataDistributor(train_dataset)
        server_dataset = DataDistribute.distribute_server(number=200)
        self.dataloader = GetDataLoader(server_dataset, shuffle=True)

        for _ in range(20):
            client = Client()
            self.clients.append(client)

            client_dataset = DataDistribute.distribute_client(number=50)
            client.dataloader = GetDataLoader(client_dataset, shuffle=True)

        self.acc_lists = []
        for Round in range(10):
            print(f"第{Round}轮训练")

            for client in self.clients:
                client.local_train()

            AggregateModel(self.clients, self.model)

            acc = evaluate(model=self.model,
                           test_loader=self.test_dataset,
                           train_dataloader=self.dataloader)
            print(f"第{Round}轮训练结束，acc:{acc}")
            self.acc_lists.append(acc)

            for client in self.clients:
                client.model.load_state_dict(self.model.state_dict())

            print(self.acc_lists)


if __name__ == '__main__':
    try:
        server = Server()
        server.train()
    except KeyboardInterrupt:
        print("训练被手动中断")
