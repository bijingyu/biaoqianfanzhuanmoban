import numpy as np
from concurrent.futures import ThreadPoolExecutor

from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import GetDataLoader
from src.dataset.MNIST.GetData import CreateHybridDataSet
from src.dataset.MNIST.GetData import CreateDataSet
from src.dataset.MNIST.GetData import DataDistributor
from src.dataset.MNIST.GetData import get_data_all_label
from src.dataset.MNIST.GetData import DatasetAugment

from src.model.function.active_select import get_aggregated_logit
from src.model.function.active_select import get_information
from src.model.function.evaluation import evaluate
from src.model.function.train import TrainModel

from src.model.CNN import TeacherMNIST
from src.model.CNN import StudentMNIST

from src.loss.hybrid import HybridWeightLoss
from src.loss.distillation import Teacher2StudentLoss

from src.utils.print_log import log_result
from src.utils.file_save_load import file_save
from src.config import *

algorithm = [
    {'mode': 'avg_random', 'need_feature': False, 'need_logit': False},
    {'mode': 'weight_random', 'need_feature': False, 'need_logit': False},
    {'mode': 'avg', 'need_feature': False, 'need_logit': False},
    {'mode': 'weight', 'need_feature': False, 'need_logit': False},
    {'mode': 'euclidean', 'need_feature': True, 'need_logit': False},
    {'mode': 'mahalanobis', 'need_feature': True, 'need_logit': False},
    {'mode': 'kde', 'need_feature': True, 'need_logit': False},
    {'mode': 'kl', 'need_feature': False, 'need_logit': True},
    {'mode': 'js', 'need_feature': False, 'need_logit': True},
    {'mode': 'cluster', 'need_feature': True, 'need_logit': False},
]

# 混合模型参数
"""
    mode: 混合训练使用教师模型还是新建一个模型
    weight: 是否使用权重损失
"""
hybrid_parameters = [
    {'mode': False, "weight": False},
    {'mode': True, "weight": False},
    {'mode': False, "weight": True},
    {'mode': True, "weight": True},
]

# 部分超参数
data = 'MNIST'  # 使用的公共数据集
client_number = 50  # 教师数量
client_pre_label = 200  # 教师端数据量/每类数据
client_label = 2  # 教师端数据类别量
server_pre_labels = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]  # 学生端数据量/每类数据


class Client:
    def __init__(self):
        self.Teacher_model = TeacherMNIST()
        self.teacher_optimizer = torch.optim.Adam(self.Teacher_model.parameters(), lr=1e-3, weight_decay=1e-4)  # 优化器
        self.teacher_criterion = torch.nn.CrossEntropyLoss(reduction='mean')

        self.teacher_dataset = None
        self.teacher_dataloader = None

        self.teacher_logit = None  # 保存用于引导学生模型的私有知识知识
        self.similarity = None
        self.labeled_list = None

        self.teacher_result = None
        self.hybrid_result = None

    # 本地训练， 使用私有数据训练， 生成知识
    def local_train(self, test_dataloader):
        print(f"客户端开始本地训练")
        # 私有数据集训练
        params, _, _ = TrainModel(model=self.Teacher_model,
                                  optimizer=self.teacher_optimizer,
                                  data_loader=self.teacher_dataloader,
                                  criterion=self.teacher_criterion,
                                  early_stop_patience=5,
                                  mode='common')

        self.Teacher_model.load_state_dict(params)

        test_result = evaluate(model=self.Teacher_model, test_loader=test_dataloader, train_dataloader=self.teacher_dataloader, mode='no_ad')
        log_result(result=test_result, role='teacher')
        self.teacher_result = np.array(test_result)

    def hybrid_train(self, test_dataloader, federated_dataset, parameter, federated_logit):
        mode, weight = parameter['mode'], parameter['weight']

        hybrid_model = TeacherMNIST()
        if mode:
            hybrid_model.load_state_dict(self.Teacher_model.state_dict())
        hybrid_optimizer = torch.optim.Adam(hybrid_model.parameters(), lr=1e-3, weight_decay=1e-4)

        # 生成混合数据
        teacher_dataset = CreateHybridDataSet(dataset=self.teacher_dataset, mode=True)
        federated_datasets = CreateHybridDataSet(dataset=federated_dataset, mode=True, similarity=self.similarity, logit=federated_logit)
        hybrid_dataset = torch.utils.data.ConcatDataset([teacher_dataset, federated_datasets])
        dataloader = GetDataLoader(hybrid_dataset, shuffle=True, drop_last=True)

        hybrid_criterion = HybridWeightLoss(temperature=5, use_weight=weight)

        params, _, _ = TrainModel(model=hybrid_model,
                                  optimizer=hybrid_optimizer,
                                  data_loader=dataloader,
                                  criterion=hybrid_criterion,
                                  early_stop_patience=5)
        hybrid_model.load_state_dict(params)

        test_result = evaluate(model=hybrid_model, test_loader=test_dataloader, train_dataloader=dataloader, mode='no_ad')
        log_result(result=test_result, role='hybrid')
        self.hybrid_result = np.array(test_result)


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

    # 初始化各个客户端的数据和模型， 以及全局数据
    def init_client_dataset(self):
        global_dataset = GetGlobalDataset(data)
        train_dataset = global_dataset.get_train_dataset()
        test_dataset = global_dataset.get_test_dataset()

        test_dataset = get_data_all_label(dataset=test_dataset, number=500)
        self.test_dataloader = GetDataLoader(test_dataset, shuffle=True)
        self.DataDistributor = DataDistributor(train_dataset)

        self.clients = []
        for i in range(client_number):
            client = Client()
            self.clients.append(client)
            label_list = np.arange(CLASS)
            client.labeled_list = np.random.choice(label_list, client_label, replace=False)
            client.teacher_dataset = self.DataDistributor.distribute_client(number=client_pre_label, labels=client.labeled_list, balance=False)
            client.teacher_dataloader = GetDataLoader(client.teacher_dataset, shuffle=True, drop_last=False)

    # 初始化服务端模型和数据
    def init_server(self, server_pre_label):
        self.Student_model = StudentMNIST()
        self.optimizer = torch.optim.Adam(self.Student_model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.student_dataset, self.student_dataset_label = self.DataDistributor.distribute_server(number=server_pre_label)

    # 信息提取
    @staticmethod
    def _generate_knowledge(client, method, aug_dataset):
        logit, similarity = get_information(
            teacher_dataset=client.teacher_dataset,
            student_dataset=aug_dataset,
            models=client.Teacher_model,
            mode=method['mode'],
            cluster_num=client_label
        )
        client.teacher_logit = logit
        if similarity is not None:
            client.similarity = similarity
        del logit, similarity

    def train(self):
        for server_pre_label in server_pre_labels:
            self.init_client_dataset()
            print(f"数据集：{data} | 客户端数量：{client_number} | 客户端预标签数量：{client_pre_label} | 客户端标签数量：{client_label}")
            base_file_name = f"{data}_{client_number}_{client_pre_label}_{client_label}"

            # 客户端本地训练
            teacher_results = []
            for client in self.clients:
                client.local_train(self.test_dataloader)
                teacher_results.append(client.teacher_result)
            teacher_results = np.concatenate(teacher_results, axis=0)
            file_save(teacher_results, f'result/teacher_test/', f'{base_file_name}.npy')

            for method in algorithm:
                print(f"算法：{method['mode']}, 服务端数据量：{server_pre_label}")
                algorithm_name = f"{method['mode']}"
                self.init_server(server_pre_label)  # 初始化服务端模型

                current_file_name = f"{base_file_name}_{server_pre_label}_{algorithm_name}"

                # 客户端标注，提取相关信息
                max_workers = 50
                weak_aug_dataset = DatasetAugment(dataset=self.student_dataset, augment_mode='weal')
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = []
                    for client in self.clients:
                        future = executor.submit(self._generate_knowledge, client, method, weak_aug_dataset)
                        futures.append(future)
                    for future in futures:
                        future.result()

                # 聚合知识
                federated_logit = get_aggregated_logit(method['mode'], self.clients, self.student_dataset_label, current_file_name, client_label / 10)

                # 生成联邦数据
                federated_dataset = CreateDataSet(self.student_dataset, federated_logit)  # 将全局数据和联邦标签结合
                strong_aug_dataset = DatasetAugment(dataset=federated_dataset, augment_mode='strong')
                federated_dataloader = GetDataLoader(strong_aug_dataset, shuffle=True, batch_size=500, drop_last=False)

                # 训练学生模型
                params, train_acc, _ = TrainModel(model=self.Student_model,
                                                  optimizer=self.optimizer,
                                                  data_loader=federated_dataloader,
                                                  criterion=self.federated_criterion,
                                                  early_stop_patience=20,
                                                  epochs=200, mode='federated', verbose=True)
                self.Student_model.load_state_dict(params)
                student_result = evaluate(model=self.Student_model, test_loader=self.test_dataloader, train_dataloader=federated_dataloader, mode='no_ad')
                student_result = np.array(student_result)
                log_result(result=student_result, role='student')

                file_save(train_acc, f'result/student_train/', f'{current_file_name}_acc.npy')
                file_save(student_result, f'result/student_test/', f'{current_file_name}.npy')


if __name__ == '__main__':
    try:
        server = Server()
        server.train()
    except KeyboardInterrupt:
        print("训练被手动中断")
