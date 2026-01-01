import numpy as np
import torch
# import torch.nn.functional as F
from torch.amp import autocast
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(train_model, train_dataloader, train_optimizer, scaler, criterion):
    size = len(train_dataloader.dataset)
    total_loss, current = 0.0, 0.0
    # predict_label = pd.DataFrame(columns=['sample_label', 'predict_label'])
    # predict_label['sample_label'] = np.argmax(train_dataloader.paper.label, axis=1)
    predict_list = []
    # sample_label = []
    label_distribution = []

    train_model.train()
    for data, target in train_dataloader:
        data, target = data.to(device), target.to(device)
        train_optimizer.zero_grad()
        if device == torch.device("cuda"):
            with autocast(device_type='cuda'):
                output = train_model(data)
                # loss = F.nll_loss(output, target, reduction='mean')
                loss = criterion(output, target)
                predict_list.append(output.argmax(dim=1))
                # sample_label.append(target.argmax(dim=1))
                # label_distribution.append(torch.sum(target, dim=0))

                target = pd.Series(target)
                label_counts = target.value_counts().sort_index()
                label_counts_reindex = label_counts.reindex(range(8), fill_value=0)
                distribution = np.array(label_counts_reindex)
                label_distribution.append(torch.tensor(distribution))

            scaler.scale(loss).backward()
            scaler.step(train_optimizer)
            scaler.update()
        else:
            output = train_model(data)
            # loss = F.nll_loss(output, target, reduction='mean')
            loss = criterion(output, target)
            predict_list.append(output.argmax(dim=1))
            # sample_label.append(target.argmax(dim=1))
            # label_distribution.append(torch.sum(target, dim=0))

            target = pd.Series(target)
            label_counts = target.value_counts().sort_index()
            label_counts_reindex = label_counts.reindex(range(8), fill_value=0)
            distribution = np.array(label_counts_reindex)
            label_distribution.append(torch.tensor(distribution))

            loss.backward()
            train_optimizer.step()

        total_loss += loss.item()  # 累加损失
        current += (output.argmax(dim=1) == torch.tensor(target)).sum().item()
    # 记录每个批次的标签分布， 组成一个二维数组
    label_distribution = pd.DataFrame(np.array(label_distribution), columns=['0', '1', '2', '3', '4', '5', '6', '7'])
    # 在最后一行添加一行空行
    label_distribution.loc[len(label_distribution)] = np.nan

    # predict_label['predict_label'] = torch.cat(predict_list, dim=0)
    # predict_label['sample_label'] = torch.cat(sample_label, dim=0)

    avg_loss = total_loss / len(train_dataloader)
    avg_acc = current / size
    predict_list = torch.cat(predict_list, dim=0)
    return avg_loss, avg_acc, predict_list, label_distribution


def test(test_dataloader, test_model, criterion):
    test_model.eval()
    size = len(test_dataloader.dataset)
    loss, correct = 0.0, 0.0
    with torch.no_grad():
        for data, target in test_dataloader:
            data, target = data.to(device), target.to(device)
            output = test_model(data)
            # loss += F.nll_loss(output, target, reduction='mean').item()
            loss += criterion(output, target).item()
            correct += (output.argmax(dim=1) == target).sum().item()
    avg_loss = loss / len(test_dataloader)
    avg_acc = correct / size
    return avg_loss, avg_acc



