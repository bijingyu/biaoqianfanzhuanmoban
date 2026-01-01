from src.config import *
import random
import torch.nn.functional as F
from src.utils.device import DeviceManager
import torch.amp as amp


class Selector:

    def __init__(self, args, global_model):
        self.global_model = global_model
        self.args = args

    def get_target_clients(self, target_cluster, clients):
        target_clients = list(filter(lambda client: client.selected_cluster == target_cluster, clients))
        print(
            f'{self.args} 算法 第{target_cluster + 1}个集群 开始客户端选择, 共有{len(target_clients)} 个客户端参与选择, 总共有{len(clients)}个客户端')
        if not target_clients:
            print(f"集群 {target_cluster + 1} 没有客户端参与训练，跳过该集群")
            return []
        return target_clients

    @staticmethod
    def sample_select(target_client):
        sample_size = max(1, round(len(target_client) * RHO))
        selected_clients = random.sample(target_client, sample_size)
        return selected_clients

    @staticmethod
    def select_for_AL(al_method, target_clients, reverse=False):
        client_least_confident = [al_method(c.train_dataloader, c.model) for c in target_clients]
        sorted_clients = sorted(zip(client_least_confident, target_clients), key=lambda x: x[0], reverse=reverse)
        select_sample = max(1, round(len(sorted_clients) * RHO))
        selected_clients = [client for (_, client) in sorted_clients[:select_sample]]
        return selected_clients

    def select_by_least_confident(self, cluster, clients):
        target_clients = self.get_target_clients(cluster, clients)
        selected_clients = self.select_for_AL(least_confidence, target_clients)
        print(f'第{cluster + 1}个集群 选择{len(selected_clients)}个客户端')
        return selected_clients

    def select_by_margin(self, cluster, clients):
        target_clients = self.get_target_clients(cluster, clients)
        selected_clients = self.select_for_AL(margin, target_clients)
        print(f'第{cluster + 1}个集群 选择{len(selected_clients)}个客户端')
        return selected_clients

    def select_by_entropy(self, cluster, clients):
        target_clients = self.get_target_clients(cluster, clients)
        selected_clients = self.select_for_AL(entropy, target_clients, reverse=True)
        print(f'第{cluster + 1}个集群 选择{len(selected_clients)}个客户端')
        return selected_clients

    def select_by_vote_entropy(self, cluster, clients):
        target_clients = self.get_target_clients(cluster, clients)
        client_vote_entropy = [vote_entropy(self.global_model, c.train_dataloader) for c in target_clients]
        sorted_clients = sorted(zip(client_vote_entropy, target_clients), key=lambda x: x[0], reverse=True)
        select_sample = max(1, round(len(sorted_clients) * RHO))
        selected_clients = [client for (_, client) in sorted_clients[:select_sample]]
        print(f'第{cluster + 1}个集群 选择{len(selected_clients)}个客户端')
        return selected_clients

    def select_by_loss(self, cluster, clients):
        target_clients = self.get_target_clients(cluster, clients)
        selected_clients = self.select_for_AL(loss, target_clients)
        print(f'第{cluster + 1}个集群 选择{len(selected_clients)}个客户端')
        return selected_clients

    def start_select(self, clients):
        selected_clients = []
        if self.args == 'FedAvg_random':
            selected_clients.extend(self.sample_select(clients))
        elif self.args == 'FedAvg_all' or self.args == 'IFCA_all':
            selected_clients.extend(clients)
        else:
            for cluster in range(CLUSTER):
                if self.args == 'IFCA_random':
                    target_clients = self.get_target_clients(cluster, clients)
                    selected_clients.extend(self.sample_select(target_clients))
                elif self.args == 'ACFL_least_confident':
                    selected_clients.extend(self.select_by_least_confident(cluster, clients))
                elif self.args == 'ACFL_margin':
                    selected_clients.extend(self.select_by_margin(cluster, clients))
                elif self.args == 'ACFL_entropy':
                    selected_clients.extend(self.select_by_entropy(cluster, clients))
                elif self.args == 'ACFL_vote_entropy':
                    selected_clients.extend(self.select_by_vote_entropy(cluster, clients))
                elif self.args == 'ACFL_loss':
                    selected_clients.extend(self.select_by_loss(cluster, clients))
        return selected_clients


# 最小置信度，计算数据集的平均最大概率，选择平均最大概率最小的几个
def least_confidence(dataloader, model):
    device_manager = DeviceManager()
    model.eval()
    total_max_probs = 0.0
    total_samples = 0

    with torch.no_grad():
        dataloader = device_manager.adjust_batch_size(dataloader)

        for data, _ in dataloader:
            data = device_manager.move_to_device(data)

            with amp.autocast(enabled=USE_AMP, device_type=DEVICE):
                outputs = model(data)
                prob = torch.softmax(outputs, dim=1)
                max_probs, _ = torch.max(prob, dim=1)
                total_max_probs += torch.sum(max_probs).item()
                total_samples += max_probs.size(0)

            # 及时释放内存
            del outputs, prob, max_probs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return total_max_probs / total_samples


# 边缘抽样，找最小的几个
def margin(dataloader, model):
    device_manager = DeviceManager()
    model.eval()
    total_margins = 0.0
    total_samples = 0

    with torch.no_grad():
        dataloader = device_manager.adjust_batch_size(dataloader)

        for data, _ in dataloader:
            data = device_manager.move_to_device(data)

            with amp.autocast(enabled=USE_AMP, device_type=DEVICE):
                outputs = model(data)
                prob = torch.softmax(outputs, dim=1)
                sorted_probs, _ = torch.sort(prob, descending=True, dim=1)
                margins = sorted_probs[:, 0] - sorted_probs[:, 1]
                total_margins += torch.sum(margins).item()
                total_samples += margins.size(0)

            # 及时释放内存
            del outputs, prob, sorted_probs, margins
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return total_margins / total_samples


# 熵，计算数据集的平均熵，选择平均熵最大的几个
def entropy(dataloader, model):
    device_manager = DeviceManager()
    model.eval()
    total_entropy = 0.0
    total_samples = 0

    with torch.no_grad():
        dataloader = device_manager.adjust_batch_size(dataloader)

        for data, _ in dataloader:
            data = device_manager.move_to_device(data)

            with amp.autocast(enabled=USE_AMP, device_type=DEVICE):
                outputs = model(data)
                prob = torch.softmax(outputs, dim=1)
                entropies = -torch.sum(prob * torch.log2(prob + 1e-10), dim=1)
                total_entropy += torch.sum(entropies).item()
                total_samples += entropies.size(0)

            # 及时释放内存
            del outputs, prob, entropies
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return total_entropy / total_samples


# 委员会查询，投票熵，找最大的几个
def vote_entropy(models, dataloader):
    device_manager = DeviceManager()
    classes = models[0].layer2.out_features
    total_entropy = 0.0
    total_samples = 0

    with torch.no_grad():
        dataloader = device_manager.adjust_batch_size(dataloader)

        for data, _ in dataloader:
            data = device_manager.move_to_device(data)

            # 计算当前batch的投票
            batch_votes = []
            for model in models:
                model.eval()
                with amp.autocast(enabled=USE_AMP, device_type=DEVICE):
                    outputs = model(data)
                    prob = torch.softmax(outputs, dim=1)
                    _, vote = torch.max(prob, dim=1)
                    batch_votes.append(vote)
                    del outputs, prob

            # 计算当前batch的投票分布
            batch_size = data.size(0)
            vote_distribution = torch.zeros((batch_size, classes), device=device_manager.device)
            for i in range(batch_size):
                votes = torch.stack([batch_votes[m][i] for m in range(len(models))])
                unique, counts = torch.unique(votes, return_counts=True)
                vote_distribution[i, unique] = counts.float()
            vote_distribution /= len(models)

            # 计算当前batch的熵
            with amp.autocast(enabled=USE_AMP, device_type=DEVICE):
                entropies = -torch.sum(vote_distribution * torch.log2(vote_distribution + 1e-10), dim=1)
                total_entropy += torch.sum(entropies).item()
                total_samples += batch_size

            # 及时释放内存
            del batch_votes, vote_distribution, entropies
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return total_entropy / total_samples


# 损失，选平均损失大的几个
def loss(dataloader, model):
    device_manager = DeviceManager()
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        dataloader = device_manager.adjust_batch_size(dataloader)

        for data, target in dataloader:
            data = device_manager.move_to_device(data)
            target = device_manager.move_to_device(target)

            with amp.autocast(enabled=USE_AMP, device_type=DEVICE):
                outputs = model(data)
                losses = F.cross_entropy(outputs, target, reduction='sum').item()
                total_loss += losses
                total_samples += target.size(0)

            # 及时释放内存
            del outputs, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return total_loss / total_samples
