import numpy as np
from torch.utils.data import Dataset
import torch

# 读取训练数据集
def load_data(filePath):
    file_name = f'{filePath}/train_data.npy'
    train_data = np.load(file_name)
    print(train_data.shape)
    print(train_data.dtype)
    print(train_data[0])
    return train_data


# 读取测试数据集
def load_label(filePath):
    file_name = f'{filePath}/train_label.npy'
    test_data = np.load(file_name)
    # print(test_data.shape)
    # print(test_data.dtype)
    # print(test_data[0])
    return test_data


class ModelDataset(Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # return self.data[idx], self.label[idx]
        data = torch.tensor(self.data[idx], dtype=torch.float32).unsqueeze(0)
        target = torch.tensor(self.label[idx], dtype=torch.long)
        return data, target


# 加载数据集
def load_dataset(filePath):
    data = load_data(filePath)
    label = load_label(filePath)

    # 将数据集划分为训练集和测试集, 随机选择0.8作为训练集合
    index = np.random.permutation(data.shape[0])
    train_index = index[:int(data.shape[0] * 0.8)]
    test_index = index[int(data.shape[0] * 0.8):]

    train_data = data[train_index]
    # train_target = np.argmax(label[train_index], axis=1)
    train_target = label[train_index]

    test_data = data[test_index]
    test_target = label[test_index]

    np.save('reshapeData/train_data.npy', train_data)
    np.save('reshapeData/train_label.npy', train_target)
    np.save('reshapeData/test_data.npy', test_data)
    np.save('reshapeData/test_label.npy', test_target)

    # 加载成Dataset
    # train_dataset = ModelDataset(train_data, train_target)
    # test_dataset = ModelDataset(test_data, test_target)

    # print(train_dataset[0])
    # return train_dataset, test_dataset


# load_dataset('../paper/0')
# load_data('../paper/1')
# load_label('../paper/1')

