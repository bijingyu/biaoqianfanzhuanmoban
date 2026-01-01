import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from DSCNN.model.CNNmodel import DSCNN
from DSCNN.model.LossFunction import FocalLoss
from torch.amp import GradScaler
from DSCNN.dataset.paper.loadData import ModelDataset
from DSCNN.model.trainModel import train
import matplotlib.pyplot as plt
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 第一分支第一层卷积核长度
kernel_size_map = [16, 32, 64, 128, 256]

if __name__ == '__main__':
    # WEIGHT_SAVE_PATH = f'./params/{FIRST_KERNEL_LENGTH}_{SECOND_KERNEL_LENGTH}'

    # for t in [16, 32, 64, 128, 256]:
    focal_loss = []
    focal_acc = []
    ce_loss = []
    ce_acc = []

    # mode = ['balance', 'shuffle']
    train_data = np.load(f'dataset/switch/balance/train/data.npy')
    train_label = np.load(f'dataset/switch/balance/train/label.npy')
    valid_data = np.load(f'dataset/switch/balance/valid/data.npy')
    valid_label = np.load(f'dataset/switch/balance/valid/label.npy')

    train_dataset = ModelDataset(train_data, train_label)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    valid_dataset = ModelDataset(valid_data, valid_label)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)
    for i in range(1):
        for j in range(1):
            WEIGHT_SAVE_PATH = f'./params/{kernel_size_map[i]}_{kernel_size_map[j]}'

            for z in range(2):

                label_table = pd.DataFrame()  # 创建一个空的DataFrame, 用来存储训练集的标签信息
                # sample_target = np.argmax(np.array(train_label.tolist()), axis=1)
                sample_target = np.array(train_label.tolist())
                label_table['label'] = sample_target
                # 这里放的是训练集的标签信息，标签分布, 按行拜访
                label_distribution = pd.DataFrame(
                    columns=['0', '1', '2', '3', '4', '5', '6', '7'])
                # label_distribution.loc[0] = np.array(train_label.sum(axis=0))
                class_counts = np.array(pd.DataFrame(train_label).value_counts().sort_index())
                label_distribution.loc[0] = class_counts
                label_distribution.loc[1] = np.nan

                model = DSCNN(FIRST_KERNEL_SIZE=4,
                              SECOND_KERNEL_SIZE=16,
                              # THIRD_KERNEL_SIZE=t,
                              num_branches=2).to(device)
                # model = AlexNet().to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
                criterion = FocalLoss(gamma=2, num_classes=8, mode='mean', class_counts=class_counts) if z == 0 else nn.CrossEntropyLoss()
                # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)
                scaler = GradScaler()

                early_stop = 10
                last_loss = float('inf')
                best_params = None
                # loss_list, acc_list = [], []

                for epoch in range(50):
                    train_loss, train_acc, predict, distribute = train(model, train_loader, optimizer, scaler,
                                                                       criterion)
                    label_table[f'epoch {epoch + 1}'] = predict
                    label_distribution = pd.concat([label_distribution, distribute], ignore_index=True)
                    # valid_loss, valid_acc = test(valid_loader, model, criterion)
                    # scheduler.step(train_loss)
                    if z == 0:
                        focal_loss.append(train_loss)
                        focal_acc.append(train_acc)
                    else:
                        ce_loss.append(train_loss)
                        ce_acc.append(train_acc)
                    print(f"Epoch {epoch + 1}, "
                          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100 :.2f}% ")
                    # f"Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_acc * 100 :.2f}%")
                    # loss_list.append(train_loss)
                    # acc_list.append(server_train_acc)  # 正确填充准确率
                    #
                    if train_loss < last_loss:
                        early_stop = 10
                        last_loss = train_loss
                        best_params = model.state_dict().copy()
                    else:
                        early_stop -= 1
                        if early_stop == 0:
                            print("Early stopping")
                            break

                # torch.save(best_params, f'{WEIGHT_SAVE_PATH}/best_model_{z}.pth')
                # print("Best model saved")
                del model
                # 保存为execl文件
                # mode = ['balance_focal', 'balance_ce']
                # label_table.to_excel(f'label_table_{mode[z]}.xlsx', index=False)
                # label_distribution.to_excel(f'label_distribution_{mode[z]}.xlsx', index=False)

    plt.figure(figsize=(10, 5))
    x = np.arange(1, 51)
    plt.plot(x, focal_acc, label='Focal Acc', color='blue')
    plt.plot(x, ce_acc, label='Ce Acc', color='red')
    plt.xlabel('round')
    plt.ylabel('Acc')
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(x, focal_loss, label='Focal Loss', color='blue')
    plt.plot(x, ce_loss, label='Ce Loss', color='red')
    plt.xlabel('round')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.show()
