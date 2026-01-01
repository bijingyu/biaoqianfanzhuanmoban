import torch
from torchvision import datasets
from torchvision import transforms

from torchvision.transforms.functional import rotate

from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import Subset
import torch.nn.functional as F
from src.config import *
import random
import numpy as np

import threading
import os

from functools import lru_cache

MNIST_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '.', 'mnist_images'))
FashionMNIST_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '.', 'fashionmnist_images'))
CIFAR10_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '.', 'cifar10_images'))


class SmartCachedDataset(Dataset):
    def __init__(self, dataset, max_cache_size=13000):
        self.dataset = dataset
        self.cache = {}
        self.cache_order = []
        self.max_cache_size = max_cache_size
        self.current_memory = 0
        # self.lock = threading.Lock()

        # 直接传递所有属性
        self.__dict__.update(dataset.__dict__)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # 检查索引是否有效
        if idx < 0 or idx >= len(self.dataset):
            raise IndexError(f"Index {idx} out of range for dataset with length {len(self.dataset)}")

        try:
            # with self.lock:
            if idx not in self.cache:
                # 如果缓存已满，清理最久未使用的数据
                if len(self.cache) >= self.max_cache_size:
                    while self.cache_order:
                        oldest_idx = self.cache_order.pop(0)
                        if oldest_idx in self.cache:
                            del self.cache[oldest_idx]
                            break

                # 尝试从原始数据集获取数据
                data = self.dataset[idx]
                self.cache[idx] = data
                self.cache_order.append(idx)

            item = self.cache[idx]
            self.current_memory += item[0].numel() * item[0].element_size()
            if self.current_memory > 2 * 1024 * 1024 * 1024:  # 2GB
                self.clear_cache()

            return item
        except Exception as e:
            # 如果发生错误，清理缓存并重试
            self.clear_cache()
            try:
                return self.dataset[idx]
            except Exception as e:
                raise RuntimeError(f"Failed to get item {idx} from dataset: {str(e)}")

    def clear_cache(self):
        # 清理缓存以释放内存
        self.cache.clear()
        self.cache_order.clear()
        self.current_memory = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __getattr__(self, name):
        # 避免无限递归：仅在底层数据集确实有该属性时返回
        if hasattr(self.dataset, name):
            return getattr(self.dataset, name)
        else:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class GetGlobalDataset(Dataset):
    def __init__(self, data_name):
        if data_name == 'MNIST':
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
        elif data_name == 'CIFAR10':
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])
        elif data_name == 'FashionMNIST':
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
        self.train_transform = transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
        ])
        self.data_name = data_name
        self.train_cache = None
        self.test_cache = None

    @lru_cache(maxsize=1)
    def _get_dataset(self, train=True):
        if self.data_name == 'MNIST':
            dataset = datasets.MNIST(
                root=MNIST_path,
                train=train,
                download=True,
                transform=self.transform
            )
            if not isinstance(dataset.targets, torch.Tensor):
                dataset.targets = torch.tensor(dataset.targets)
            dataset.targets = dataset.targets.clone().detach()  # 确保 client_targets 是 torch.Tensor
            return SmartCachedDataset(dataset)
        if self.data_name == 'CIFAR10':
            dataset = datasets.CIFAR10(
                root=CIFAR10_path,
                train=train,
                download=True,
                transform=self.transform
            )
            if not isinstance(dataset.targets, torch.Tensor):
                dataset.targets = torch.tensor(dataset.targets)
            dataset.targets = dataset.targets.clone().detach()
            return SmartCachedDataset(dataset)
        if self.data_name == 'FashionMNIST':
            dataset = datasets.FashionMNIST(
                root=FashionMNIST_path,
                train=train,
                download=True,
                transform=self.train_transform
            )
            if not isinstance(dataset.targets, torch.Tensor):
                dataset.targets = torch.tensor(dataset.targets)
            dataset.targets = dataset.targets.clone().detach()
            return SmartCachedDataset(dataset)
        return None

    @lru_cache(maxsize=1)
    def get_train_dataset(self):
        return self._get_dataset(train=True)

    @lru_cache(maxsize=1)
    def get_test_dataset(self):
        return self._get_dataset(train=False)


# 数据分发器
class DataDistributor:
    def __init__(self, dataset):
        self.dataset = dataset
        self.selected_indices = []  # 用于记录已经选择的数据索引

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # 从原始数据集获取数据和标签
        data, label = self.dataset[index]
        return data, label

    def distribute_client(self, number, labels=None, shuffle=True, balance=False):  # number表示一个标签可以拥有的做多数据量
        labels = labels if labels is not None else np.arange(CLASS)
        client_indices = []
        for i, label in enumerate(labels):
            # 目标索引
            label_indices = np.where(self.dataset.targets.numpy() == label)[0].tolist()
            # selected_indices_set = set(self.selected_indices)
            label_indices = [idx for idx in label_indices]
            # 选择数量
            data_number = random.randint(number // 2, number) if not balance else number
            available = min(len(label_indices), data_number)
            available = available + 1 if available % 2 == 1 else available
            # 随机选择
            selected = random.sample(label_indices, available)
            self.selected_indices.extend(selected)
            #  去重
            self.selected_indices = list(set(self.selected_indices))
            client_indices.extend(selected)

        # 打乱顺序
        if shuffle:
            random.shuffle(client_indices)

        return Subset(self, client_indices)

    def distribute_server(self, number, labels=None, shuffle=True):
        labels = labels if labels is not None else np.arange(CLASS)
        server_indices = []
        for i, label in enumerate(labels):
            # 获取当前标签的所有索引
            label_indices = np.where(self.dataset.targets.numpy() == label)[0].tolist()

            # 不排除已选索引（不记录已选索引）
            available = min(len(label_indices), number)  # 直接取可用数量
            available = max(available, 0)  # 确保非负

            if available <= 0:
                continue  # 跳过无可用样本的标签

            # 随机抽样（不记录到selected_indices）
            selected = random.sample(label_indices, available)
            server_indices.extend(selected)

        if shuffle:
            random.shuffle(server_indices)

        dataset = Subset(self, server_indices)
        data_label = [dataset[i][1] for i in range(len(dataset))]
        return dataset, data_label

    def distribute_test(self, number, labels=None, shuffle=True):
        labels = labels if labels is not None else np.arange(CLASS)
        selected_indices = []
        for i, label in enumerate(labels):
            label_indices = np.where(self.dataset.targets.numpy() == label)[0].tolist()
            selected_indices_set = set(self.selected_indices)
            label_indices = [idx for idx in label_indices if idx not in selected_indices_set]

            available = min(len(label_indices), number)
            available = available + 1 if available % 2 == 1 else available

            selected = random.sample(label_indices, available)
            self.selected_indices.extend(selected)
            selected_indices.extend(selected)
        if shuffle:
            random.shuffle(selected_indices)

        dataset = Subset(self, selected_indices)
        return dataset


def get_data_all_label(dataset, number, shuffle=True):
    labels = np.arange(CLASS)
    selected_indices = []
    for i, label in enumerate(labels):
        label_indices = np.where(dataset.targets.numpy() == label)[0].tolist()
        indices = random.sample(label_indices, number)
        selected_indices.extend(indices)

    if shuffle:
        random.shuffle(selected_indices)

    dataset = Subset(dataset, selected_indices)

    return dataset


# 将数据和标签合并成一个数据集
class CreateDataSet(Dataset):
    def __init__(self, dataset, logit, mode='federated'):
        self.dataset = dataset
        self.logit = logit
        self.mode = mode

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data, targets = self.dataset[idx]
        return data, targets, self.logit[idx]


class CreateHybridDataSet(Dataset):
    def __init__(self, dataset, score=None, mode=True, is_hard=True, num_classes=10, logit=None, similarity=None, beta=0.5):
        self.dataset = dataset
        self.score = torch.as_tensor(score, dtype=torch.float32) if score is not None else None
        self.logit = torch.as_tensor(logit, dtype=torch.float32) if logit is not None else None
        self.mode = mode
        self.is_hard = is_hard
        self.num_classes = num_classes
        self.similarity = similarity
        self.beta = beta

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = torch.as_tensor(self.dataset[idx][0])  # 始终返回 Tensor
        if self.mode:
            return self._get_weighted_item(idx, data)
        else:
            return self._get_unweighted_item(idx, data)

    def _get_weighted_item(self, idx, data):
        idx_score = self.score[idx] if self.score is not None else torch.tensor(1.0)
        idx_similarity = self.similarity[idx] if self.similarity is not None else torch.tensor(1.0)
        weight = self.beta * idx_score + (1 - self.beta) * (1 - idx_similarity)
        is_federated_flag = torch.tensor(1.0)  # 默认表示为伪标签样本

        if self.logit is not None:
            target = self.logit[idx]
            label = target.argmax(dim=0) if self.is_hard else target
        else:
            target = torch.as_tensor(self.dataset[idx][1])
            label = target if self.is_hard else F.one_hot(target, self.num_classes).float()
            is_federated_flag = torch.tensor(0.0)  # 原始数据

        return data, label, weight, is_federated_flag

    def _get_unweighted_item(self, idx, data):
        item = self.dataset[idx]

        target = torch.as_tensor(item[1]) if len(item) == 2 else torch.as_tensor(item[2])
        label = target.argmax(dim=0) if not self.is_hard and target.dim() > 0 else target
        label = label if self.is_hard else F.one_hot(label, self.num_classes).float()

        return data, label


def GetDataLoader(dataset, shuffle=False, drop_last=True, batch_size=BATCH_SIZE):
    num_workers = 0  # 设置为大于 0 的值
    persistent_workers = num_workers > 0  # 简写形式
    prefetch_factor = 2 if num_workers > 0 else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,  # 关键修复
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )


class DPDataset(Dataset):

    def __init__(self, dataset, noise_multiplier=0.035):
        self.dataset = dataset
        self.noise_multiplier = noise_multiplier

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        noise = torch.randn_like(image) * self.noise_multiplier
        image += noise.numpy() * 255

        return image, label


class DataAugmentation(Dataset):
    def __init__(self, dataset, angle):
        self.dataset = dataset
        self.angle = angle

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        image = rotate(image, self.angle)
        return image, label


def data_augmentation(dataset, angle):
    return DataAugmentation(dataset, angle)


class DatasetAugment(Dataset):
    def __init__(self, dataset, augment_mode):
        self.dataset = dataset
        self.augment_mode = augment_mode
        self.weak_aug = transforms.Compose([
            transforms.RandomResizedCrop(32),       # 随机裁剪
            transforms.RandomHorizontalFlip(),      # 随机翻转
            transforms.ToTensor(),                  # 转为Tensor
        ])

        self.strong_aug = transforms.Compose([
            transforms.RandomResizedCrop(32),       # 随机裁剪
            transforms.RandomHorizontalFlip(),      # 随机翻转
            transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5),  # 颜色抖动
            transforms.RandomRotation(30),          # 随机旋转
            transforms.ToTensor(),                  # 转为Tensor
        ])
        if self.augment_mode == 'weak':
            self.transform = self.weak_aug
        elif self.augment_mode == 'strong':
            self.transform = self.strong_aug

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        dataset = self.dataset[idx]
        if len(dataset) == 2:
            image, label = dataset
            image = self.transform(image)
            return image, label
        else:
            image, label, logit = dataset
            image = self.transform(image)
            return image, label, logit
