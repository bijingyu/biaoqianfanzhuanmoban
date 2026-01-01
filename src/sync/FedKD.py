import torch.nn as nn
import torch

from src.model.CNN import TeacherMNIST
from src.model.CNN import StudentMNIST

from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import get_data_all_label
from src.dataset.MNIST.GetData import CreateDataSet
from src.dataset.MNIST.GetData import DataDistributor
from src.dataset.MNIST.GetData import GetDataLoader

from src.model.function.train import TrainModel
from src.model.function.evaluation import evaluate
from src.model.function.active_select import get_information
from src.model.function.aggregate import AggregateModel

from src.loss.distillation import Teacher2StudentLoss

global_dataset = GetGlobalDataset("mnist")
train_dataset = global_dataset.get_train_dataset()
test_dataset = global_dataset.get_test_dataset()


class Client:
    def __init__(self):
        self.model = TeacherMNIST()
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.train_dataset = None
        self.train_dataloader = None
        self.logit = None

    def local_train(self, global_dataloader, test_dataloader):
        print(f"客户端开始本地训练")

        self.criterion.index = 0

        params = TrainModel(model=self.model,
                            epochs=10,
                            optimizer=self.optimizer,
                            data_loader=self.train_dataloader,
                            criterion=self.criterion)
        self.model.load_state_dict(params)

        logit, _, _ = get_information(student_dataset=global_dataloader,
                                      models=self.model)

        acc = evaluate(model=self.model,
                       test_loader=test_dataloader,
                       train_dataloader=self.train_dataset)
        print(f"客户端训练结束, acc:{acc}")

        self.logit = logit


class Server:
    def __init__(self):
        self.model = None
        self.criterion = Teacher2StudentLoss(reduction='mean', temperature=10, alpha=0.5)
        self.optimizer = None
        self.clients = []

        self.server_dataset = None
        self.server_dataloader = None
        self.server_data_label = None
        self.test_dataset = get_data_all_label(dataset=test_dataset, number=300)
        self.test_dataloader = GetDataLoader(self.test_dataset, shuffle=True)

        self.acc_lists = []

    def train(self):
        print(f"开始训练，服务器初始化")

        self.model = StudentMNIST()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        DataDistribute = DataDistributor(train_dataset)
        self.server_dataset, self.server_data_label = DataDistribute.distribute_server(number=200)
        self.server_dataloader = GetDataLoader(self.server_dataset, shuffle=True)

        for _ in range(20):
            client = Client()
            self.clients.append(client)

            client.train_dataset = DataDistribute.distribute_client(number=200)
            client.train_dataloader = GetDataLoader(client.train_dataset, shuffle=True)

        self.acc_lists = []
        for Round in range(10):
            print(f"第{Round}轮训练")

            for client in self.clients:
                client.local_train(global_dataloader=self.server_dataloader,
                                   test_dataloader=self.test_dataloader)

            aggregate_logit = AggregateModel(clients=self.clients, model=self.model)

            federated_dataset = CreateDataSet(self.server_dataset, aggregate_logit)
            federated_dataloader = GetDataLoader(federated_dataset, shuffle=True, batch_size=500, drop_last=False)

            params = TrainModel(model=self.model,
                                epochs=10,
                                data_loader=federated_dataloader,
                                optimizer=self.optimizer,
                                criterion=self.criterion,
                                mode='federated')

            self.model.load_state_dict(params)

            acc = evaluate(model=self.model,
                           test_loader=self.test_dataloader,
                           train_dataloader=self.server_dataset)

            for client in self.clients:
                client.model.load_state_dict(self.model.state_dict())

            print(f"第{Round}轮训练结束，acc:{acc}")
            self.acc_lists.append(acc)


if __name__ == '__main__':
    try:
        server = Server()
        server.train()
    except KeyboardInterrupt:
        print("训练被手动中断")
