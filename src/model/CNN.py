import torch.nn as nn
import torch.nn.functional as F
from src.config import *


# 保持原始Conv类完全不变
class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding_mode='same', dim=1):
        super().__init__()
        if dim == 1:
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride)
            nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
            if self.conv.bias is not None:
                nn.init.constant_(self.conv.bias, 0)
        elif dim == 2:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride)
            nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
            if self.conv.bias is not None:
                nn.init.constant_(self.conv.bias, 0)
        else:
            raise ValueError("dim must be 1 or 2")
        self.stride = stride
        self.kernel_size = kernel_size
        self.dim = dim
        self.padding_mode = padding_mode

    def forward(self, x):
        if self.padding_mode == 'same':
            if self.dim == 1:
                input_length = x.size(2)
                if isinstance(self.kernel_size, tuple):
                    kernel_size = self.kernel_size[0]
                else:
                    kernel_size = self.kernel_size
                output_length = (input_length + self.stride - 1) // self.stride
                total_padding = max((output_length - 1) * self.stride + kernel_size - input_length, 0)
                P_left = total_padding // 2
                P_right = total_padding - P_left
                x = F.pad(x, (P_left, P_right))
            elif self.dim == 2:
                input_height = x.size(2)
                input_width = x.size(3)
                if isinstance(self.kernel_size, tuple):
                    kernel_height, kernel_width = self.kernel_size
                else:
                    kernel_height = kernel_width = self.kernel_size
                output_height = (input_height + self.stride - 1) // self.stride
                output_width = (input_width + self.stride - 1) // self.stride
                total_padding_height = max((output_height - 1) * self.stride + kernel_height - input_height, 0)
                total_padding_width = max((output_width - 1) * self.stride + kernel_width - input_width, 0)
                P_top = total_padding_height // 2
                P_bottom = total_padding_height - P_top
                P_left = total_padding_width // 2
                P_right = total_padding_width - P_left
                x = F.pad(x, (P_left, P_right, P_top, P_bottom))
        return self.conv(x)


# 保留原始MNIST模型
class StudentMNIST(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.to(DEVICE)
        self.conv = nn.Sequential(
            Conv(in_channels, 8, (3, 3), 1, dim=2),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            Conv(8, 32, (3, 3), 1, dim=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(32, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        feature = self.conv(x)
        fc = self.fc(feature)
        return feature, fc


class TeacherMNIST(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.to(DEVICE)
        self.conv = nn.Sequential(
            Conv(in_channels, 8, (3, 3), 1, dim=2),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            Conv(8, 16, (3, 3), 1, dim=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            Conv(16, 32, (3, 3), 1, dim=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(32, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        feature = self.conv(x)
        fc = self.fc(feature)
        return feature, fc



