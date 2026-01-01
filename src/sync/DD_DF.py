import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

from src.dataset.MNIST.GetData import GetGlobalDataset
from src.dataset.MNIST.GetData import GetDataLoader
from src.dataset.MNIST.GetData import CreateDataSet
from src.dataset.MNIST.GetData import CreateHybridDataSet
from src.dataset.MNIST.GetData import DataDistributor
from src.dataset.MNIST.GetData import get_data_all_label

from src.model.function.active_select import get_aggregated_logit
from src.model.function.active_select import get_information
from src.model.function.evaluation import evaluate
from src.model.function.train import TrainModel

from src.model.CNN import TeacherMNIST
from src.model.CNN import StudentMNIST

from src.loss.hybrid import HybridWeightLoss
from src.loss.distillation import Teacher2StudentLoss
from src.loss.hybrid import compute_consistency

from src.utils.print_log import log_result
from src.utils.file_save_load import file_save
from src.utils.label_reversal import reverse_labels  # 导入标签反转函数
from src.config import *

"""
    私有数据：教师的数据，有部分类别标签的数据
    全局数据：学生的数据，有全部类别标签的数据
    测试数据：用来测试性能的数据，有全部类别标签的数据

    根据相似度联邦蒸馏
    1. 教师模型聚合收敛
    2. 教师模型对全局数据标注logit，生成相似度
    3. 学生为每条数据选择知识
        3.1 根据相似度选择前top-k
        3.2 委员会投票，选择最集中的知识
    4. 生成联邦数据集，训练学生模型
    5. 联邦数据集返回教师端，生成混合数据集
    6. 优化教师模型，混合数据集中的联邦数据反向权重损失
"""


algorithm_list = [
    {'mode': 'euclidean', 'need_feature': True, 'need_logit': False},
    {'mode': 'mahalanobis', 'need_feature': True, 'need_logit': False},
    {'mode': 'kde', 'need_feature': True, 'need_logit': False},
    {'mode': 'cluster', 'need_feature': True, 'need_logit': False},
]

# 部分超参数
data = 'MNIST'  # 使用的公共数据集
client_number = 50  # 教师数量
client_pre_label = 200  # 教师端数据量/每类数据
client_label = 2  # 教师端数据类别量
server_pre_label = 500  # 学生端数据量/每类数据
algorithms = ['euclidean']
is_finish = False


class Client:
    def __init__(self):
        self.Teacher_model = TeacherMNIST()
        self.Hybrid_model = TeacherMNIST()
        self.teacher_optimizer = torch.optim.Adam(self.Teacher_model.parameters(), lr=1e-3, weight_decay=1e-4)  # 优化器

        self.teacher_dataset = None
        self.teacher_dataloader = None

        self.teacher_logit = None  # 保存用于引导学生模型的私有知识知识
        self.hybrid_logit = None
        self.similarity = None
        self.labeled_list = None
        self.teacher_result = None
        self.hybrid_result = None

    # 本地训练， 使用私有数据训练， 生成知识
    def local_train(self, test_dataloader, enable_label_reversal=True, reversal_type="random", reversal_ratio=0.5):
        print(f"客户端开始本地训练{'(启用标签反转)' if enable_label_reversal else ''}")
        criterion = torch.nn.CrossEntropyLoss(reduction='mean')

        def reversed_dataloader(dataloader, num_classes=10):
            for batch in dataloader:
                data, targets = batch[:2]
                if enable_label_reversal:
                    # 对标签进行反转
                    targets = reverse_labels(
                        targets, 
                        reverse_type=reversal_type, 
                        reverse_ratio=reversal_ratio,
                        num_classes=num_classes
                    )
                yield [data, targets] + batch[2:]  # 保留原batch的其他字段
        
        # 私有数据集训练（使用反转后的dataloader）
        reversed_loader = reversed_dataloader(self.teacher_dataloader)

        # 私有数据集训练
        params, _, _ = TrainModel(model=self.Teacher_model,
                                  optimizer=self.teacher_optimizer,
                                  data_loader=reversed_loader,
                                  criterion=criterion,
                                  early_stop_patience=5,
                                  mode="common")

        self.Teacher_model.load_state_dict(params)

        test_result = evaluate(model=self.Teacher_model, test_loader=test_dataloader, train_dataloader=self.teacher_dataloader, mode='no_ad')
        log_result(test_result, 'teacher')
        self.teacher_result = np.array(test_result)

    def hybrid_train(self, test_dataloader, federated_dataset, score, federated_logit):
        print('开始混合训练')
        self.Hybrid_model.load_state_dict(self.Teacher_model.state_dict())
        optimizer = torch.optim.Adam(self.Hybrid_model.parameters(), lr=1e-3, weight_decay=1e-4)
        teacher_dataset = CreateHybridDataSet(dataset=self.teacher_dataset, is_hard=False)
        federated_datasets = CreateHybridDataSet(dataset=federated_dataset, score=score, logit=federated_logit, is_hard=False, similarity=self.similarity, beta=0.5)
        hybrid_dataset = torch.utils.data.ConcatDataset([teacher_dataset, federated_datasets])
        train_dataloader = GetDataLoader(hybrid_dataset, shuffle=True, drop_last=True)
        criterion = HybridWeightLoss(temperature=5, use_weight=True)

        params, _, _ = TrainModel(model=self.Hybrid_model,
                                  optimizer=optimizer,
                                  data_loader=train_dataloader,
                                  criterion=criterion,
                                  epochs=20,
                                  early_stop_patience=5,
                                  mode="hybrid")

        self.Hybrid_model.load_state_dict(params)

        test_result = evaluate(model=self.Hybrid_model, test_loader=test_dataloader, train_dataloader=train_dataloader, mode='no_ad')
        log_result(test_result, 'hybrid')
        self.hybrid_result = np.array(test_result)


# ---------------------- 新增：标签反转工具函数 ----------------------
def reverse_label(labels, reverse_prob=1.0, reverse_mode="mnist"):
    """
    标签反转函数
    :param labels: 原始标签张量/列表
    :param reverse_prob: 反转概率（0-1，1.0表示全部反转）
    :param reverse_mode: 反转模式，mnist=9-label，random=随机反转
    :return: 反转后的标签
    """
    labels = torch.tensor(labels) if not isinstance(labels, torch.Tensor) else labels
    reversed_labels = labels.clone()
    
    # 生成需要反转的掩码（按概率）
    reverse_mask = torch.rand(len(labels)) < reverse_prob
    
    if reverse_mode == "mnist":
        # MNIST专属反转：0↔9,1↔8,2↔7,3↔6,4↔5
        reversed_labels[reverse_mask] = 9 - reversed_labels[reverse_mask]
    elif reverse_mode == "random":
        # 随机反转：打乱标签
        shuffled_labels = reversed_labels[reverse_mask].clone()
        torch.randperm(len(shuffled_labels))
        reversed_labels[reverse_mask] = shuffled_labels
    
    return reversed_labels


class Server:
    def __init__(self,reverse_client_label=True, reverse_prob=1.0, reverse_mode="mnist"):

         # 新增标签反转相关参数
        self.reverse_client_label = reverse_client_label  # 是否反转客户端标签
        self.reverse_prob = reverse_prob                  # 反转概率
        self.reverse_mode = reverse_mode                  # 反转模式

        self.test_criterion = torch.nn.CrossEntropyLoss(reduction='mean')
        self.federated_criterion = Teacher2StudentLoss(reduction='mean', temperature=2, alpha=0)
        self.Student_model = None
        self.optimizer = None

        self.DataDistributor = None
        self.test_dataloader = None

        self.student_dataset_label = None
        self.student_dataset = None

        self.federated_logit = None
        self.logit_history = None
        self.confidence_history = None
        self.score = None

        self.clients = []

        self.initial_confidence_history = None

    # 初始化各个客户端的数据和模型， 以及全局数据
    def init_client_dataset(self):
        global_dataset = GetGlobalDataset(data)
        train_dataset = global_dataset.get_train_dataset()
        test_dataset = get_data_all_label(dataset=global_dataset.get_test_dataset(), number=500)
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
    def init_server(self):
        self.Student_model = StudentMNIST()
        self.optimizer = torch.optim.Adam(self.Student_model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.student_dataset, self.student_dataset_label = self.DataDistributor.distribute_server(number=server_pre_label)

    # 信息提取
    def _generate_knowledge(self, client, method, mode='teacher'):
        model = client.Teacher_model if mode == 'teacher' else client.Hybrid_model
        logit, similarity = get_information(
            teacher_dataset=client.teacher_dataset,
            student_dataset=self.student_dataset,
            models=model,
            mode=method['mode'],
            cluster_num=client_label,
        )
        if mode == 'teacher':
            client.teacher_logit = logit
        else:
            client.hybrid_logit = logit
        if similarity is not None:
            client.similarity = similarity
        del logit, similarity

    def _update_pseudo_label_history(self, soft_label, alpha=0.7, threshold=0.8, penalty_strength=0.2):
        logit = torch.softmax(soft_label, dim=1)
        probs, pseudo = logit.max(dim=1)
        pseudo = pseudo.unsqueeze(1)

        entropy = -torch.sum(logit * torch.log(logit + 1e-10), dim=1)
        confidence = (1 - entropy / torch.log(torch.tensor(soft_label.shape[1], device=soft_label.device))) * probs

        if self.logit_history is None:
            self.logit_history = pseudo
            self.confidence_history = confidence.unsqueeze(1)
            self.initial_confidence_history = confidence.clone()
            self.score = confidence
            return

        # 更新历史
        self.logit_history = torch.cat([self.logit_history, pseudo], dim=1)
        self.confidence_history = torch.cat([self.confidence_history, confidence.unsqueeze(1)], dim=1)
        sample_consistency, overall_consistency = compute_consistency(self.logit_history)

        # 置信度趋势奖励：是否变好
        self.initial_confidence_history = torch.minimum(self.initial_confidence_history, self.confidence_history.mean(dim=1))
        trend_bonus = (confidence > self.confidence_history[:, 0]).float() * 0.2

        # 惩罚：初始置信度低的样本
        penalty = ((self.initial_confidence_history < threshold).float()) * penalty_strength

        # 基础得分
        base_score = alpha * sample_consistency + (1 - alpha) * confidence
        adjusted_score = (base_score + trend_bonus - penalty).clamp(min=0.0)

        # 高一致性+高初始置信度的样本设为高分
        mask = (sample_consistency > 0.95) & (self.initial_confidence_history > 0.5)
        self.score = torch.where(mask, torch.full_like(adjusted_score, 0.99), adjusted_score)

    def _client_train(self, file_name):
        teacher_results = None
        for client in self.clients:
            client.local_train(self.test_dataloader)
            teacher_results = client.teacher_result if teacher_results is None else np.vstack([teacher_results, client.teacher_result])
        file_save(teacher_results, f'./result/teacher_test/', f'{file_name}.npy')

    def train(self):
        for algorithm in algorithms:
            self.initial_confidence_history = None
            self.logit_history = None
            self.confidence_history = None
            self.score = None

            self.init_client_dataset()  # 初始化各个客户端的数据和模型， 以及全局数据
            self.init_server()  # 初始化服务端模型
            base_file_name = f"{data}_{client_number}_{client_pre_label}_{client_label}_{server_pre_label}_{algorithm}"

            # 训练学生模型
            self._client_train(file_name=base_file_name)
            alg_index = next((i for i, d in enumerate(algorithm_list) if d["mode"] == algorithm), None)

            # 客户端标注，提取相关信息
            max_workers = 50
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                for client in self.clients:
                    future = executor.submit(self._generate_knowledge, client, algorithm_list[alg_index], mode='teacher')
                    futures.append(future)
                for future in futures:
                    future.result()

            # 生成联邦数据
            self.federated_logit = get_aggregated_logit(algorithm, self.clients, self.student_dataset_label, base_file_name, client_label / 10)
            federated_dataset = CreateDataSet(self.student_dataset, self.federated_logit)  # 将全局数据和联邦标签结合
            federated_dataloader = GetDataLoader(federated_dataset, shuffle=True, batch_size=500, drop_last=False)

            # 训练学生模型
            params, train_acc, _ = TrainModel(model=self.Student_model,
                                              optimizer=self.optimizer,
                                              data_loader=federated_dataloader,
                                              criterion=self.federated_criterion,
                                              early_stop_patience=20,
                                              epochs=100, mode='federated', verbose=True)
            self.Student_model.load_state_dict(params)

            # 测试
            student_result = evaluate(model=self.Student_model, test_loader=self.test_dataloader, train_dataloader=federated_dataloader, mode='no_ad')
            student_result = np.array(student_result)
            log_result(student_result, 'student')

            # 保存结果
            file_save(np.array(train_acc), f'result/student_teacher_train/', f'{base_file_name}.npy')
            file_save(student_result, f'result/student_teacher_test/', f'{base_file_name}.npy')

            # 混合训练
            student_results = []
            hybrid_results = []
            for i in range(5):
                self._update_pseudo_label_history(soft_label=self.federated_logit)
                hybrid_result = []
                for client in self.clients:
                    client. hybrid_train(test_dataloader=self.test_dataloader, federated_dataset=self.student_dataset, federated_logit=self.federated_logit, score=self.score)
                    hybrid_result.append(client.hybrid_result)

                hybrid_result = np.vstack(hybrid_result)
                hybrid_result = np.mean(hybrid_result, axis=0)
                hybrid_results.append(hybrid_result)
                # 客户端标注，提取相关信息
                max_workers = 50
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = []
                    for client in self.clients:
                        future = executor.submit(self._generate_knowledge, client, algorithm_list[alg_index], mode='hybrid')
                        futures.append(future)
                    for future in futures:
                        future.result()

                self.federated_logit = get_aggregated_logit(algorithm, self.clients, self.student_dataset_label, base_file_name, client_label / 10)

                # 再次定义一个学生模型
                Student_model = StudentMNIST()
                optimizer = torch.optim.Adam(Student_model.parameters(), lr=1e-3, weight_decay=1e-4)
                federated_dataset = CreateDataSet(self.student_dataset, self.federated_logit)  # 将全局数据和联邦标签结合
                federated_dataloader = GetDataLoader(federated_dataset, shuffle=True, batch_size=500, drop_last=False)

                # 训练学生模型
                params, train_acc, _ = TrainModel(model=Student_model,
                                                  optimizer=optimizer,
                                                  data_loader=federated_dataloader,
                                                  criterion=self.federated_criterion,
                                                  early_stop_patience=20,
                                                  epochs=100, mode='federated', verbose=True)
                self.Student_model.load_state_dict(params)

                # 测试
                student_result = evaluate(model=self.Student_model, test_loader=self.test_dataloader, train_dataloader=federated_dataloader, mode='no_ad')
                student_result = np.array(student_result)
                log_result(student_result, 'student')
                student_results.append(student_result)

            # 保存结果
            student_results = np.vstack(student_results)
            hybrid_results = np.vstack(hybrid_results)
            file_save(student_results, f'result/student_hybrid_test/', f'{base_file_name}.npy')
            file_save(hybrid_results, f'result/hybrid_test/', f'{base_file_name}.npy')


if __name__ == '__main__':
    try:
        server = Server()
        server.train()
    except KeyboardInterrupt:
        print("训练被手动中断")
