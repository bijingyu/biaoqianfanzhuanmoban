from src.model.CNN import TeacherMNIST, StudentMNIST
from src.config import *
from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import get_data_all_label
from src.dataset.MNIST.GetData import DataDistributor
from src.dataset.MNIST.GetData import GetDataLoader
from src.dataset.MNIST.GetData import CreateDataSet

from src.model.function.train import TrainModel
from src.model.function.evaluation import evaluate
from src.model.function.active_select import get_information
from src.model.function.aggregate import AggregateLogit_avg
from src.loss.distillation import Teacher2StudentLoss

global_dataset = GetGlobalDataset("mnist")
train_dataset = global_dataset.get_train_dataset()
test_dataset = global_dataset.get_test_dataset()


class Client:
    def __init__(self):
        self.model = TeacherMNIST()
        self.criterion1 = Teacher2StudentLoss(reduction='mean')
        self.criterion2 = torch.nn.CrossEntropyLoss(reduction='mean')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.train_dataloader = None
        self.client_dataset = None
        self.logit = None

    def local_train(self, server_logit, student_dataset, test_dataloader):
        print(f"客户端开始本地训练")
        mode = 'common' if server_logit is None else 'federated'
        criterion = self.criterion1 if mode == 'federated' else self.criterion2
        if mode == 'federated':
            client_dataset = CreateDataSet(self.client_dataset, server_logit)
            client_dataloader = GetDataLoader(client_dataset, shuffle=True, batch_size=500, drop_last=False)
        else:
            client_dataloader = self.train_dataloader
        params = TrainModel(model=self.model,
                            epochs=10,
                            optimizer=self.optimizer,
                            data_loader=client_dataloader,
                            criterion=criterion)

        self.model.load_state_dict(params)

        logit, _, _ = get_information(student_dataset=student_dataset,
                                      models=self.model)

        acc = evaluate(model=self.model,
                       test_loader=test_dataloader,
                       train_dataloader=self.client_dataset)
        print(f"客户端训练结束, acc:{acc}")
        self.logit = logit


class Server:
    def __init__(self):
        self.model = StudentMNIST()
        self.criterion = Teacher2StudentLoss(reduction='mean', temperature=10, alpha=0.5)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.clients = []
        self.agg_logits = None

        self.server_dataset = None
        self.server_dataloader = None
        self.server_dataset_label = None
        self.test_dataset = get_data_all_label(dataset=test_dataset, number=300)
        self.test_dataloader = GetDataLoader(self.test_dataset, shuffle=True)

        self.acc_lists = []

    def train(self):
        print(f"开始训练，服务器初始化")
        DataDistribute = DataDistributor(train_dataset)
        self.server_dataset, self.server_dataset_label = DataDistribute.distribute_server(number=500)
        self.server_dataloader = GetDataLoader(self.server_dataset, shuffle=True)
        for _ in range(20):
            client = Client()
            self.clients.append(client)

            client.client_dataset = DataDistribute.distribute_client(number=200)
            client.train_dataloader = GetDataLoader(client.client_dataset, shuffle=True)

        self.acc_lists = []
        for Round in range(10):
            print(f"第{Round}轮训练")

            for client in self.clients:
                client.local_train(self.agg_logits)

            self.agg_logits = AggregateLogit_avg(clients=self.clients,
                                                 data_label=self.server_dataset_label,
                                                 file_name='./path')

            self.server_dataset = CreateDataSet(self.server_dataset, self.agg_logits)
            self.server_dataloader = GetDataLoader(self.server_dataset, shuffle=True, batch_size=500, drop_last=False)

            params, _, _ = TrainModel(model=self.model,
                                      optimizer=self.optimizer,
                                      data_loader=self.server_dataloader,
                                      criterion=self.criterion,
                                      early_stop_patience=20,
                                      epochs=200,
                                      mode='federated',
                                      verbose=True)
            self.model.load_state_dict(params)

            acc = evaluate(model=self.model,
                           test_loader=self.test_dataloader,
                           train_dataloader=self.server_dataloader)
            print(f"第{Round}轮训练结束, acc:{acc}")
            self.acc_lists.append(acc)

        print(self.acc_lists)


if __name__ == '__main__':
    try:
        server = Server()
        server.train()
    except KeyboardInterrupt:
        print("训练被手动中断")
