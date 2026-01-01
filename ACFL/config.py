ws_config = {
    'server_ip': 'localhost',
    'server_port': 8765,
    'client_timeout': 5,
    'heartbeat_interval': 0.5  # 心跳间隔（秒）
}

fl_config = {
    'target_loss': 0.01,  # 目标损失值
    'max_federated_round': 50,  # 最大联邦轮次
    'first_wait_time': 60 * 0.2,  # 第一次等待时间（秒）
    'cluster': 4,  # 集群数量
    'sigma': 3,
    'rho': 0.7,  # rho值,参与率
    'zeta': 0.05,
    'num_client': 300,
    'image_pre_client': 600,  # 增加每个客户端的数据量
    'batch_size': 20,
    'epoch': 20,  # 增加本地训练轮次
    'round': 30,  # 增加联邦训练轮次
    'learn_rate': 0.01,  # 降低学习率
    'momentum': 0.9  # 添加动量项
}
