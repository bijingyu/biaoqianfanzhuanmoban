from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt


#   读取文件

# print(len(result))
# print(list(result[0].values())[0]['accuracy'])


def double_result(path):
    file_path = Path(path)
    size_map = np.array([16, 32, 64, 128, 256])
    with open(file_path, 'r') as f:
        result = json.load(f)
    index = 0
    acc_map = np.zeros((5, 5))
    loss_map = np.zeros((5, 5))
    for i in range(len(size_map)):
        for j in range(i, len(size_map)):
            # print(list(result[index].values())[0]['accuracy'][0])
            acc_map[i, j] = list(result[index].values())[0]['accuracy'][0]
            loss_map[i, j] = list(result[index].values())[0]['loss'][0]
            acc_map[j, i] = list(result[index].values())[0]['accuracy'][0]
            loss_map[j, i] =list(result[index].values())[0]['loss'][0]

            index += 1
            if index == len(result):
                break

    print(f'双分支: {acc_map * 100}')
    print(f'双分支{loss_map}')

    # 创建画布
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title("Double Branch Kernel Size", fontsize=14, pad=20)

    # 绘制热力表格
    heatmap = ax.imshow(acc_map * 100, cmap=plt.cm.Blues, vmin=90, vmax=98)

    # 添加颜色条
    cbar = plt.colorbar(heatmap, ax=ax)
    cbar.set_label('Accuracy', rotation=270, labelpad=15)

    # 设置坐标轴标签
    ax.set_xticks(np.arange(len(size_map)))
    ax.set_yticks(np.arange(len(size_map)))
    ax.set_xticklabels(size_map)
    ax.set_yticklabels(size_map)
    ax.set_xlabel("Second Branch Kernel Size", fontsize=12)
    ax.set_ylabel("First Branch Kernel Size", fontsize=12)

    for i in range(len(size_map)):
        for j in range(len(size_map)):
            text = ax.text(j, i, f'{acc_map[i, j]*100:.2f}',
                           ha="center", va="center", color="w")

    plt.tight_layout()
    plt.show()


def single_result(path):
    file_path = Path(path)
    size_map = np.array([16, 32, 64, 128, 256])
    with open(file_path, 'r') as f:
        result = json.load(f)
    acc_map = np.zeros((1, 5))
    loss_map = np.zeros((1, 5))
    for i in range(len(size_map)):
        acc_map[0, i] = list(result[i].values())[0]['accuracy'][0]
        loss_map[0, i] = list(result[i].values())[0]['loss'][0]

    print(f'单分支: {acc_map * 100}')
    print(f'单分支{loss_map}')

    fig, ax = plt.subplots(figsize=(8, 6))

    # 自定义柱子位置
    bar_positions = np.array([5, 10, 15, 20, 25])  # 这里可以根据需要调整柱子的位置

    ax.bar(bar_positions, acc_map[0] * 100, width=2.5)

    # 设置 x 轴刻度位置为自定义的柱子位置
    ax.set_xticks(bar_positions)
    # 设置 x 轴刻度标签为 size_map 的值
    ax.set_xticklabels(size_map)
    ax.set_xlabel("Kernel Size", fontsize=12)

    # 设置 y 轴范围，稍微扩大一点以显示更清晰
    ax.set_ylim(85, 92)

    # 设置 y 轴刻度，让刻度更密集，显示更明显
    y_ticks = np.arange(85, 92, 0.5)
    ax.set_yticks(y_ticks)
    ax.set_ylabel("Accuracy", fontsize=12)

    # 设置标题
    ax.set_title('Single Branch Kernel Size')

    # 显示图表
    plt.show()


def tripe_result(path):
    file_path = Path(path)
    size_map = np.array([16, 32, 64, 128, 256])
    with open(file_path, 'r') as f:
        result = json.load(f)

    a_list = np.zeros((4, 5, 5))
    loss_list = np.zeros((4, 5, 5))
    for t in range(4):
        index = 0
        for i in range(len(size_map)):
            for j in range(i, len(size_map)):
                # acc_map[i, j] = np.mean(list(result[index].values())[0]['accuracy'])
                a_list[t, i, j] = list(result[t * 15 + j].values())[0]['accuracy'][0]
                a_list[t, j, i] = list(result[t * 15 + j].values())[0]['accuracy'][0]
                loss_list[t, i, j] = list(result[t * 15].values())[0]['loss'][0]
                loss_list[t, j, i] = list(result[t * 15].values())[0]['loss'][0]

                index += 1
                if index == 15:
                    break
    print(a_list)
    fig, axs = plt.subplots(2, 2, figsize=(18, 12))
    plt.subplots_adjust(hspace=0.3, wspace=0.25)
    colors = plt.cm.viridis(np.linspace(0, 1, 5))  # 使用5种不同颜色区分行

    # 遍历每个子图
    for idx, ax in enumerate(axs.flat):
        matrix = a_list[idx]
        x = np.arange(len(size_map))  # x轴位置 (0-4)
        width = 0.15  # 每个柱子的宽度

        # 为每一行绘制柱状图
        for row in range(5):
            positions = x + row * width  # 计算柱子位置
            ax.bar(positions, matrix[row], width, color=colors[row], label=size_map[row])

            # 添加数值标签（可选）
            # for bar in bars:
            #     height = bar.get_height()
            #     ax.text(bar.get_x() + bar.get_width() / 2, height,
            #             f'{height:.3f}', ha='center', va='bottom', fontsize=8)

        # 设置子图属性
        ax.set_title(size_map[idx], fontsize=12, pad=10)
        ax.set_xticks(x + 2 * width)  # 将标签居中
        ax.set_xticklabels(size_map)
        ax.set_ylim(0.9, 0.98)
        ax.set_xlabel("first layer kernel size")
        ax.set_ylabel("accuracy")
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        # 只在第一个子图添加图例
        if idx == 0:
            # ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
            ax.legend()
    plt.suptitle("triple branch", y=0.98, fontsize=14)
    plt.show()


if __name__ == '__main__':
    # single_result('./result/single.json')
    # double_result('./result/double.json')
    tripe_result('./result/triple.json')
