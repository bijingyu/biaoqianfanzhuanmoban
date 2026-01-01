# 这里放一些工具函数
import time
import random
import matplotlib.pyplot as plt


def client_index(target_key, target_value, client_list):
    return next((index for index, client in enumerate(client_list) if client.get(target_key) == target_value), None)


def generate_client_id():
    return f"client_{int(time.time())}_{random.randint(1000, 9999)}"


def plot_line(x, y_info, x_label, y_label, title):
    plt.figure(figsize=(10, 5))

    for y in y_info:
        plt.plot(x, y['value'], label=y['label'], color=y['color'])
        plt.scatter(x, y['value'], color=y['color'])

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend()
    plt.xticks(x)
    plt.grid(True)

    plt.show()
