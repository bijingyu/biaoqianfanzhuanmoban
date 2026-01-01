# import torch
from torch.utils.data import DataLoader
from torch.cuda import memory_allocated
from src.config import *


class DeviceManager:
    def __init__(self):
        self.device = DEVICE
        if torch.cuda.is_available() and USE_AMP:
            self.scaler = torch.amp.GradScaler(enabled=True)
        else:
            self.scaler = None
        self.current_batch_size = BATCH_SIZE

    def should_switch_device(self):
        if not DYNAMIC_DEVICE_SWITCH or self.device.type != 'cuda':
            return False

        total_memory = torch.cuda.get_device_properties(0).total_memory
        used_memory = memory_allocated()
        return used_memory / total_memory > GPU_MEMORY_THRESHOLD

    def adjust_batch_size(self, dataloader):
        if self.should_switch_device():
            self.current_batch_size = max(MIN_BATCH_SIZE,
                                          self.current_batch_size // BATCH_SIZE_SCALE_FACTOR)
            return DataLoader(
                dataloader.dataset,
                batch_size=self.current_batch_size,
                shuffle=True,
                num_workers=min(4, CPU_THREADS),
                pin_memory=True
            )
        return dataloader

    def move_to_device(self, data):
        if self.should_switch_device():
            self.device = torch.device('cpu')
        return data.to(self.device, non_blocking=True)

    @staticmethod
    def get_available_device():
        # 获取可用的设备
        if torch.cuda.is_available():
            # 如果有多个GPU，选择内存使用最少的
            if torch.cuda.device_count() > 1:
                min_memory = float('inf')
                best_device = None
                for i in range(torch.cuda.device_count()):
                    mem_used = memory_allocated(i)
                    if mem_used < min_memory:
                        min_memory = mem_used
                        best_device = i
                return torch.device(f'cuda:{best_device}')
            return torch.device('cuda:0')
        return torch.device('cpu')

    @staticmethod
    def release_device(device):
        # 释放设备资源
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    @staticmethod
    def get_client_device(client):
        # 获取客户端对应的设备
        if torch.cuda.is_available():
            device_id = hash(client) % torch.cuda.device_count()
            return torch.device(f'cuda:{device_id}')
        return torch.device('cpu')
