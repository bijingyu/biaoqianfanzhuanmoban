import torch
from torch import nn, optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from model import Network
from torchvision.transforms import functional as F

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


if __name__ == '__main__':
    # 图像的预处理
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),  # 转换为单通道灰度图
        transforms.ToTensor()  # 转换为张量
    ])

    # 读入并构造数据集
    train_dataset = datasets.ImageFolder(root='./mnist_images/train', transform=transform)
    print("train_dataset length: ", len(train_dataset))

    # 小批量的数据读入
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    print("train_loader length: ", len(train_loader))

    # 如果有验证集的话，也进行相应的加载
    # valid_dataset = datasets.ImageFolder(root='./mnist_images/valid', transform=transform)
    # valid_loader = DataLoader(valid_dataset, batch_size=64, shuffle=False)

    model = Network().to(device)  # 模型本身，它就是我们设计的神经网络，并移动到指定设备上
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # 设置学习率为 0.001
    criterion = nn.CrossEntropyLoss()  # 分类问题，使用交叉熵损失误差

    best_accuracy = 0.0  # 用于跟踪最佳验证准确率

    # 进入模型的迭代循环
    for epoch in range(10):  # 外层循环，代表了整个训练数据集的遍历次数
        print(f"Epoch {epoch + 1}\n-------------------------------")

        # 训练
        train_acc, train_loss = train(train_loader, model, criterion, optimizer)

        # 验证（如果有验证集的话）
        # valid_acc, valid_loss = validate(valid_loader, model, criterion)

        # 保存最佳模型（这里假设没有验证集，直接根据训练准确率保存）
        if train_acc > best_accuracy:
            best_accuracy = train_acc
            torch.save(model.state_dict(), 'best_mnist.pth')  # 保存最佳模型

    print("Done!")
