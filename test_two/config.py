import random

import numpy as np

ws_config = {
    'server_ip': 'localhost',
    'server_port': 8765,
    'client_timeout': 5,
    'heartbeat_interval': 0.5  # 心跳间隔（秒）
}

delay_config = {
    'selection_timeout': 0.5,  # 选择超时时间（秒）
    'down_timeout': 0.019,
    'up_timeout': 0.019,
    'train_timeout': 15.538,
    'wait_delay_time': 0.5
}

server_config = {
    'alpha': 50000.5,
    'beta': 0.10,
    'omega': 0.3,
}

client_config = {
    'computing_capability': 312.5,
    'dataset_size': random.randint(2000, 4000),  # 模拟数据集大小
    'local_update_number': 1,  # 本地更新轮数
    'power_factor': 10 ** -14,  # 模拟服务器的能耗因子
    'min_train_time': 0.5,  # 本地训练的最小时间
    'max_train_time': 3.5  # 本地训练的最大时间
}

fl_config = {

    'target_loss': 0.01,  # 目标损失值pyho
    'max_federated_round': 20,  # 最大联邦轮次
    'max_federated_round': 30,  # 最大联邦轮次
    'rho_list': [round(0.1 + i * 0.1, 1) for i in range(int((1.0 - 0.1) / 0.1) + 1)],  # 需要的ρ值
    'first_wait_time': 600 * 0.1,  # 第一次等待时间（秒）

    'target_loss': 0.01,  # 目标损失值
    'max_federated_round': 20,  # 最大联邦轮次
    'rho_list': [round(0.1 + i * 0.1, 1) for i in range(int((1.0 - 0.1) / 0.1) + 1)],  # 需要的ρ值
    'client_number': np.linspace(50, 500, 10),
    'min_dataset_size': np.linspace(500, 5000, 10),
    'fix_rho': 0.3,
    'first_wait_time': 60 * 2.0  # 第一次等待时间（秒）

}
