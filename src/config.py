import torch

# 设备配置
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = True and torch.cuda.is_available()  # 启用混合精度训练
GPU_MEMORY_THRESHOLD = 0.8  # GPU内存使用阈值，超过则使用CPU
CPU_THREADS = torch.get_num_threads()  # 获取CPU线程数

# 动态资源分配
DYNAMIC_DEVICE_SWITCH = True  # 启用动态设备切换
MIN_BATCH_SIZE = 32  # 最小batch size
MAX_BATCH_SIZE = 256  # 最大batch size
BATCH_SIZE_SCALE_FACTOR = 2  # batch size调整步长

# 其他配置
ANGLE_ARR = torch.tensor([0, 90, 180, 270])
CLUSTER = 4
NUM_CLIENT = 15
IMAGE_PRE_CLIENT = 600  # 增加每个客户端的数据量
EPOCH = 10  # 增加训练轮数
ROUND = 20
CLASS = 10

SIGMA = 3  # 增加每个客户端可见的标签数量
RHO = 0.2
ZETA = 0.05

BATCH_SIZE = 512  # 增加批量大小
LEARN_RATE = 0.00001  # 调整学习率
TARGET_LOSS = 0.001

NOISE_CONFIG = {
    0: {'type': 'gaussian', 'std': 0.1},  # 集群1：弱高斯噪声
    1: {'type': 'gaussian', 'std': 0.3},  # 集群2：强高斯噪声
    2: {'type': 'salt_pepper', 'prob': 0.1},  # 集群3：低密度椒盐噪声
    3: {'type': 'uniform', 'scale': 0.4}  # 集群4：均匀噪声
}

# 标签反转配置
LABEL_REVERSAL = {
    "enable": True,          # 全局开关
    "type": "random",        # 反转类型：random/flip_all/fixed
    "ratio": 0.5,            # 随机反转比例
    "num_classes": 10        # 类别数
}
