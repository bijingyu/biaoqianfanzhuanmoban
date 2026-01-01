import numpy as np
from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import GetDataLoader
from src.dataset.MNIST.GetData import DataDistributor
from src.dataset.MNIST.GetData import get_data_all_label

from src.model.function.evaluation import evaluate
from src.model.function.train import TrainModel

from src.model.CNN import StudentMNIST

from src.loss.distillation import Teacher2StudentLoss

from src.utils.print_log import log_result
from src.utils.file_save_load import file_save
from src.config import *

# 部分超参数
data = 'MNIST'  # 使用的公共数据集
client_number = 50  # 教师数量
client_pre_label = 200  # 教师端数据量/每类数据
client_label = 2  # 教师端数据类别量
server_pre_label = 550  # 学生端数据量/每类数据


class Server:
    def __init__(self):
        self.test_criterion = torch.nn.CrossEntropyLoss(reduction='mean')
        self.federated_criterion = Teacher2StudentLoss(reduction='mean', temperature=2, alpha=0)
        self.Student_model = None
        self.optimizer = None

        self.DataDistributor = None
        self.test_dataloader = None

        self.student_dataset = None
        self.student_dataset_label = None
        self.clients = []

    # 初始化服务端模型和数据
    def init_server(self, server_pre_label):
        global_dataset = GetGlobalDataset(data)
        train_dataset = global_dataset.get_train_dataset()
        test_dataset = global_dataset.get_test_dataset()

        test_dataset = get_data_all_label(dataset=test_dataset, number=500)
        self.test_dataloader = GetDataLoader(test_dataset, shuffle=True)
        self.DataDistributor = DataDistributor(train_dataset)

        self.Student_model = StudentMNIST()
        self.optimizer = torch.optim.Adam(self.Student_model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.student_dataset, self.student_dataset_label = self.DataDistributor.distribute_server(number=server_pre_label)

    def train(self):
        for rounds in range(20):
            print(f"数据集：{data} | 客户端数量：{client_number} | 客户端预标签数量：{client_pre_label} | 客户端标签数量：{client_label}")
            base_file_name = f"{data}_{client_number}_{client_pre_label}_{client_label}"

            self.init_server(server_pre_label)  # 初始化服务端模型
            current_file_name = f"{base_file_name}_{server_pre_label}_{rounds}_training"

            federated_dataloader = GetDataLoader(self.student_dataset, shuffle=True, batch_size=500, drop_last=False)

            # 训练学生模型
            params, train_acc, _ = TrainModel(model=self.Student_model,
                                              optimizer=self.optimizer,
                                              data_loader=federated_dataloader,
                                              criterion=self.federated_criterion,
                                              early_stop_patience=20,
                                              epochs=200, mode='common', verbose=True)
            self.Student_model.load_state_dict(params)
            student_result = evaluate(model=self.Student_model, test_loader=self.test_dataloader, train_dataloader=federated_dataloader, mode='no_ad')
            student_result = np.array(student_result)
            log_result(result=student_result, role='student')

            file_save(np.array(train_acc), f'result/student_train/', f'{current_file_name}_acc.npy')
            file_save(np.array(student_result), f'result/student_test/', f'{current_file_name}.npy')


if __name__ == '__main__':
    try:
        server = Server()
        server.train()
    except KeyboardInterrupt:
        print("训练被手动中断")
