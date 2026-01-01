import torch
from torch import nn, optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from model import Network
from torchvision.transforms import functional as F
import numpy as np

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 定义训练函数
def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.train()  # 将模型设置为训练模式
    train_loss, correct = 0, 0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # 前向传播
        pred = model(X)
        loss = loss_fn(pred, y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        # 每迭代100个小批量，打印一次损失和准确率
        if batch > 0 and batch % 100 == 0:
            current = (batch + 1) * len(X)
            print(f"Train: [{current:>5d}/{size:>5d}] "
                  f"Loss: {loss.item():>7f} "
                  f"Acc: {(correct / current):>8f}")

    train_loss /= num_batches
    correct /= size
    print(f"Train Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {train_loss:>8f} \n")
    return correct, train_loss

# 定义验证函数（如果需要）
def validate(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()  # 将模型设置为评估模式
    val_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            val_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    val_loss /= num_batches
    correct /= size
    print(f"Validation Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {val_loss:>8f} \n")
    return correct, val_loss

# 对每个组的数据集进行增强
def augment_data(indices, dataset, rotations=[0, 90, 180, 270]):
    augmented_images = []
    for index in indices:
        image, label = dataset[index]
        for angle in rotations:
            rotated_image = F.rotate(image, angle)
            augmented_images.append((rotated_image, label))
    return augmented_images

# 自定义 Dataset 类
class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, label = self.data[idx]
        return img, label

if __name__ == '__main__':
    # 图像的预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载 MNIST 数据集
    mnist_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

    # 获取所有类别的索引
    all_indices = {i: np.where(mnist_train.targets == i)[0] for i in range(10)}

    # 分配三组客户端
    specific_class_1 = np.random.choice([i for i in range(10)], 1)[0]
    group_one_indices = np.random.choice(all_indices[specific_class_1], 600, replace=False)

    other_classes_2 = np.random.choice([i for i in range(10) if i != specific_class_1], 2, replace=False)
    group_two_indices = []
    for cls in [specific_class_1] + list(other_classes_2):
        group_two_indices.append(np.random.choice(all_indices[cls], 200, replace=False))
    group_two_indices = np.concatenate(group_two_indices)

    third_group_classes = np.random.choice([i for i in range(10) if i != specific_class_1], 3, replace=False)
    group_three_indices = []
    for cls in third_group_classes:
        group_three_indices.append(np.random.choice(all_indices[cls], 200, replace=False))
    group_three_indices = np.concatenate(group_three_indices)

    # 对每个组的数据集进行增强
    augmented_group_one = augment_data(group_one_indices, mnist_train)
    augmented_group_two = augment_data(group_two_indices, mnist_train)
    augmented_group_three = augment_data(group_three_indices, mnist_train)

    # 创建增强后的数据集
    augmented_dataset_one = AugmentedDataset(augmented_group_one)
    augmented_dataset_two = AugmentedDataset(augmented_group_two)
    augmented_dataset_three = AugmentedDataset(augmented_group_three)

    # 创建 DataLoader
    train_loader_one = DataLoader(augmented_dataset_one, batch_size=64, shuffle=True)
    train_loader_two = DataLoader(augmented_dataset_two, batch_size=64, shuffle=True)
    train_loader_three = DataLoader(augmented_dataset_three, batch_size=64, shuffle=True)

    # 初始化模型、优化器和损失函数
    model = Network().to(device)  # 模型本身，它就是我们设计的神经网络，并移动到指定设备上
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # 设置学习率为 0.001
    criterion = nn.CrossEntropyLoss()  # 分类问题，使用交叉熵损失误差

    best_accuracy = 0.0  # 用于跟踪最佳验证准确率

    # 进入模型的迭代循环
    for epoch in range(10):  # 外层循环，代表了整个训练数据集的遍历次数
        print(f"Epoch {epoch + 1}\n-------------------------------")

        # 训练第一组
        train_acc, train_loss = train(train_loader_one, model, criterion, optimizer)

        # 训练第二组
        train_acc, train_loss = train(train_loader_two, model, criterion, optimizer)

        # 训练第三组
        train_acc, train_loss = train(train_loader_three, model, criterion, optimizer)

        # 保存最佳模型（这里假设没有验证集，直接根据训练准确率保存）
        if train_acc > best_accuracy:
            best_accuracy = train_acc
            torch.save(model.state_dict(), 'revolve_mnist.pth')  # 保存最佳模型

    print("Done!")