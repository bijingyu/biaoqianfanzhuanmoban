from filelock import FileLock
import torch
import numpy as np
import os
from src.config import DEVICE


def safe_save(data, path):
    with FileLock(path + ".lock"):
        torch.save(data, path)


def safe_load(path):
    with FileLock(path + ".lock"):
        return torch.load(path, map_location=DEVICE, weights_only=True)


def file_save(data, path, file_name):
    """
    保存数据到指定路径下的文件中，支持Tensor和numpy数组类型。

    Args:
        data (torch.Tensor or np.ndarray): 要保存的数据
        path (str): 文件夹路径
        file_name (str): 文件名（不带扩展名）
    """
    # 如果路径不存在则创建
    if not os.path.exists(path):
        os.makedirs(path)

    # 根据数据类型选择保存方式
    if isinstance(data, torch.Tensor):
        file_path = os.path.join(path, f"{file_name}.pt")
        torch.save(data, file_path)
    elif isinstance(data, np.ndarray):
        file_path = os.path.join(path, f"{file_name}.npy")
        np.save(file_path, data)
    elif isinstance(data, list):
        save_data = np.array(data)
        file_save(save_data, path, file_name)
    else:
        raise TypeError(f"Unsupported data type for saving: {type(data)}")
