import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
import torch
import os

current_dir = Path(__file__).resolve().parent


# 写入结果
def write_result(server_loss, server_score, alg, file_name, client_score=None, client_loss=None,):
    try:
        data = {
            alg: {
                'server_score': format2json(server_score),
                'server_loss': format2json(server_loss),
            }
        }
        if client_loss is not None and client_score is not None:
            data[alg]['client_score'] = format2json(client_score)
            data[alg]['client_loss'] = format2json(client_loss)

        input_file = f'./result/{file_name}'
        file_path = Path(input_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # 读取已有数据或初始化空列表
        existing_data = []
        if file_path.exists() and file_path.stat().st_size > 0:
            with open(file_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                if not isinstance(existing_data, list):
                    raise ValueError(f"文件 {file_name} 的格式错误，无法处理数据")

        updated = False
        for idx, entry in enumerate(existing_data):
            if alg in entry:
                existing_data[idx] = data  # 更新现有数据
                updated = True
                break
        if not updated:
            existing_data.append(data)  # 追加新数据

        # 写入临时文件后替换原文件
        temp_file = f"{file_name}.tmp"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(existing_data, f, indent=4, ensure_ascii=False)
        Path(temp_file).replace(file_path)

        print('文件写入成功')

    except Exception as e:
        print(f"写入文件失败: {str(e)}")
        raise


# 格式化数据为JSON
def format2json(obj):
    if isinstance(obj, torch.Tensor):
        return format2json(obj.detach().cpu().numpy())
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, (list, tuple)):
        return [format2json(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: format2json(v) for k, v in obj.items()}
    else:
        return obj


def read_result_name(file):
    result_dir = current_dir.parent / 'sync' / 'result'
    file_oath = os.path.join(result_dir, file)

    with open(file_oath, 'r', encoding='utf-8') as f:
        existing_data = json.load(f)
        if not isinstance(existing_data, list):
            raise ValueError(f"文件 {file_oath} 的格式错误，无法处理数据")

        data = existing_data[0].get(file.split('.')[0], {})

        client_score = data.get('client_score', [])
        server_score = data.get('server_score', [])

        # # 将列表转换为 PyTorch 张量
        # client_score_tensor = torch.tensor(client_score)
        # server_score_tensor = torch.tensor(server_score)
        #
        # # 计算最大值
        # client_score_max, _ = torch.max(client_score_tensor, dim=1)
        # server_score_max = torch.max(server_score_tensor).unsqueeze(0)

        client_loss = data.get('client_loss', [])
        server_loss = data.get('server_loss', [])

        # # 将列表转换为 PyTorch 张量
        # client_loss_tensor = torch.tensor(client_loss)
        # server_loss_tensor = torch.tensor(server_loss)
        #
        # # 计算最大值
        # client_loss_max, _ = torch.min(client_loss_tensor, dim=1)
        # server_loss_max = torch.min(server_loss_tensor).unsqueeze(0)
        #
        # # 确保 client_loss_max 和 server_loss_max 是二维张量，形状为 (n, 1)
        # client_loss_max_expanded = client_loss_max.unsqueeze(1)
        # server_loss_max_expanded = server_loss_max.unsqueeze(1)
        #
        # # 拼接两个张量
        # max_loss = torch.cat((client_loss_max_expanded, server_loss_max_expanded), dim=0)
        # max_score = torch.cat((client_score_max.unsqueeze(1), server_score_max.unsqueeze(1)), dim=0)
        #
        # print(f"Max Loss: {max_loss[:, 0]}")
        # print(f"Max Score: {max_score[:, 0]}")

        # # 画图
        plt.figure(figsize=(10, 6))

        plt.subplot(1, 2, 1)
        # plt.plot(client_score, label='client_score', color='blue')
        plt.plot(server_score, label='server_score', color='green')
        # for i in range(len(client_score)):
        #     print(i)
        plt.plot(client_score, label=f'client_score', color='blue')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Training Accuracy')
        plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(server_loss, label='server_loss', color='green')
        # for i in range(len(client_loss)):
        plt.plot(client_loss, label=f'client_loss', color='blue')
        # plt.plot(client_loss, label='client_loss', color='blue')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.show()


def read_result():
    # 读取目标文件夹下的文件名
    result_dir = current_dir.parent / 'sync' / 'result'
    file_names = [f for f in result_dir.glob('*.json') if f.is_file()]
    alg = ['FedAvg', 'FedBiKD_privacy_data', 'FedKD_privacy_data']
    acc_mean = []
    acc_max = []

    for file_path in file_names:
        try:
            # 读取文件
            with open(file_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                if not isinstance(existing_data, list):
                    raise ValueError(f"文件 {file_path.name} 的格式错误，无法处理数据")

                file_max = []
                for i in range(len(existing_data)):
                    alg_name = alg[file_names.index(file_path)].split('.')[0]
                    acc = existing_data[i].get(f'{alg_name}_{i}', {}).get('accuracy', [])
                    file_max.append(max(acc) if acc else 0)

                acc_mean.append(np.mean(file_max))
                acc_max.append(max(file_max))

        except Exception as e:
            print(f"读取文件 {file_path.name} 失败: {str(e)}")

    return acc_mean, acc_max


# 绘制结果
def draw_result(file_name):
    # out_file = f'./result/{file_name}'
    file_path = Path(file_name)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # 读取数据
    if not file_path.exists() or file_path.stat().st_size == 0:
        raise FileNotFoundError(f"文件 {file_name} 不存在或为空")
    with open(file_path, 'r', encoding='utf-8') as f:
        existing_data = json.load(f)

    # 创建图表
    fig, ((ax3, ax4)) = plt.subplots(1, 2, figsize=(10, 6))
    fig.suptitle('Training Accuracy and Loss Analysis', fontsize=14)

    # 颜色和线型配置
    colors = plt.cm.tab10.colors  # 使用内置颜色循环
    line_styles = ['--', '-', ':', ':', ':', ':', ':', ':']  # 使用不同的线型

    alg_list = [list(item.keys())[0] for item in existing_data]

    for alg_idx, alg_name in enumerate(alg_list):
        data = existing_data[alg_idx][alg_name]

        # 绘制每个簇的曲线
        # for cluster_idx in range(len(data['accuracy'])):
        #     ax1.plot(
        #         data['accuracy'][cluster_idx],
        #         label=f'{alg_name}-Cluster{cluster_idx}',
        #         color=colors[cluster_idx % len(colors)],
        #         linestyle=line_styles[alg_idx % len(line_styles)]
        #     )
        #     ax2.plot(
        #         data['loss'][cluster_idx],
        #         color=colors[cluster_idx % len(colors)],
        #         linestyle=line_styles[alg_idx % len(line_styles)]
        #     )

        # 绘制均值曲线
        if alg_name == 'FedAvg_random':
            acc_mean = data['accuracy']
            loss_mean = data['loss']
        else:
            acc_mean = np.mean(data['accuracy'], axis=0)
            loss_mean = np.mean(data['loss'], axis=0)

        ax3.plot(
            acc_mean,
            label=f'{alg_name}',
            color=colors[alg_idx % len(colors)],
            linestyle=line_styles[alg_idx % len(line_styles)]
        )
        ax4.plot(
            loss_mean,
            label=f'{alg_name}',
            color=colors[alg_idx % len(colors)],
            linestyle=line_styles[alg_idx % len(line_styles)]
        )

    # 统一设置子图属性
    for ax, title in zip([ax3, ax4], ['Accuracy Mean', 'Loss Mean']):
        ax.set(xlabel='Round', ylabel=title.split()[0], title=title)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True)

    plt.tight_layout()
    plt.show()


# draw_result('150_0.2_0.01.json')
if __name__ == '__main__':
    # acc_mean, acc_max = read_result()
    # print(f'acc_mean: {acc_mean}')
    # print(f'acc_max: {acc_max}')

    read_result_name('DDFLKD.json')
