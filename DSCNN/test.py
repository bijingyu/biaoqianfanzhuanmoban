import torch
from torch.utils.data import DataLoader
from DSCNN.model.CNNmodel import DSCNN
from DSCNN.model.LossFunction import FocalLoss
import json
from pathlib import Path
import numpy as np
from DSCNN.dataset.paper.loadData import ModelDataset
from DSCNN.model.trainModel import test
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 第一分支第一层卷积核长度
# FIRST_KERNEL_LENGTH = 256
# SECOND_KERNEL_LENGTH = 256
kernel_size_map = [16, 32, 64, 128, 256]


if __name__ == '__main__':

    # 数据文件路径
    DATA_FILE_PATH = 'dataset/paper/reshapeData'
    # # 获取测试数据集, 加载数据集
    test_data = np.load(f'{DATA_FILE_PATH}/test_data.npy')
    test_label = np.load(f'{DATA_FILE_PATH}/test_label.npy')
    test_dataset = ModelDataset(test_data, test_label)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

    criterion = FocalLoss(gamma=2, alpha=0.25, number_classes=16, mode='mean')

    for t in range(len(kernel_size_map) - 1):
        for i in range(len(kernel_size_map)):
                for j in range(i, len(kernel_size_map)):
                    WEIGHT_SAVE_PATH = f'./params/triple/{kernel_size_map[t]}/{kernel_size_map[i]}_{kernel_size_map[j]}'
                    print(t, i, j, WEIGHT_SAVE_PATH)
                    loss_list = []
                    acc_list = []
                    for _ in range(100):
                        for z in range(10):
                            # 加载模型, 模型参数
                            model = DSCNN(FIRST_KERNEL_SIZE=kernel_size_map[i],
                                          SECOND_KERNEL_SIZE=kernel_size_map[j],
                                          THIRD_KERNEL_SIZE=kernel_size_map[t],
                                          num_branches=3).to(device)  # 重新初始化模型
                            model.load_state_dict(torch.load(f'{WEIGHT_SAVE_PATH}/best_model_{z}.pth',
                                                             map_location=device, weights_only=True))  # 加载不同的模型参数文件
                            test_loss, test_acc = test(test_loader, model, criterion)
                            loss_list.append(test_loss)
                            acc_list.append(test_acc)
                            print(f'Test Loss: {test_loss}, Test Acc: {test_acc * 100}')
                            del model

                    # 读取现有的测试结果
                    result_file = Path('result/triple.json')
                    existing_result = []
                    if result_file.exists() and result_file.stat().st_size > 0:
                        with open(result_file, 'r') as f:
                            existing_result = json.load(f)

                    key_name = f'{kernel_size_map[t]}_{kernel_size_map[i]}_{kernel_size_map[j]}'
                    found = False
                    for data in existing_result:
                        if key_name in data:
                            data[key_name]['accuracy'].append(np.mean(acc_list))
                            data[key_name]['loss'].append(np.mean(loss_list))
                            found = True
                            break

                    if not found:
                        existing_result.append({
                            key_name: {
                                'accuracy': [np.mean(acc_list)],
                                'loss': [np.mean(loss_list)]
                            }
                        })

                    # 写入
                    with open(result_file, 'w') as f:
                        json.dump(existing_result, f)

                    print('写入测试数据')
