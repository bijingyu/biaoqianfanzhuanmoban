import torch
import torch.nn as nn
import torch.nn.functional as F


# import math

class SamePaddingConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride)
        self.stride = stride
        self.kernel_size = kernel_size

    def forward(self, x):
        input_length = x.size(1)
        output_length = (input_length + self.stride - 1) // self.stride
        total_padding = max((output_length - 1) * self.stride + self.kernel_size - input_length, 0)
        P_left = total_padding // 2
        P_right = total_padding - P_left
        x = F.pad(x, (P_left, P_right))
        return self.conv2d(x)


class DSCNN(nn.Module):
    def __init__(self, FIRST_KERNEL_SIZE, SECOND_KERNEL_SIZE=None, THIRD_KERNEL_SIZE=None, num_branches=1):
        super().__init__()
        self.num_branches = num_branches
        self.branch1 = self._make_branch(FIRST_KERNEL_SIZE)
        self.branch2 = self._make_branch(SECOND_KERNEL_SIZE) if num_branches >= 2 else None
        self.branch3 = self._make_branch(THIRD_KERNEL_SIZE) if num_branches == 3 else None
        self.fc = nn.Sequential(
            nn.Linear(16 * 4 * 2, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 10),
            nn.ReLU(),
        )

    def _make_branch(self, kernel_size):
        return nn.Sequential(
            SamePaddingConv1d(3, 16, kernel_size, 5),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(2, 1),
            SamePaddingConv1d(16, 16 * 2, 2, 1),
            nn.BatchNorm1d(16 * 2),
            nn.MaxPool1d(2, 1),
            SamePaddingConv1d(16 * 2, 16 * 4, 2, 1),
            nn.BatchNorm1d(16 * 4),
            nn.MaxPool1d(2, 1),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):
        x = x.view(-1, 28 * 28).unsqueeze(1)
        x1 = self.branch1(x)
        branches = [x1]
        if self.num_branches >= 2:
            x2 = self.branch2(x)
            branches.append(x2)
        if self.num_branches == 3:
            x3 = self.branch3(x)
            branches.append(x3)
        x = torch.cat(branches, dim=1)
        x = x.view(x.size(0), -1)
        return x, self.fc(x)


class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        self.conv = nn.Sequential(
            SamePaddingConv1d(1, 16, 5, 1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            SamePaddingConv1d(16, 32, 5, 1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            SamePaddingConv1d(32, 32, 5, 1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),

            SamePaddingConv1d(32, 32, 5, 1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(32),

            SamePaddingConv1d(32, 32, 5, 1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),
            nn.AdaptiveAvgPool1d(6),
        )

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(6 * 32, 256),
            nn.ReLU(inplace=True),

            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),

            nn.Linear(256, 16),
            nn.ReLU(),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        x = self.conv(x)
        # 将特征图展平
        x = x.view(x.size(0), -1)  # 这里将形状调整为 (batch_size, 6 * 32)
        x = self.fc(x)
        return x


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            SamePaddingConv1d(1, 16, 32, 8),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(2, 2),

            SamePaddingConv1d(16, 32, 5, 1),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2, 2),
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 160, 120),
            nn.ReLU(),
            nn.Linear(120, 16),
            nn.ReLU(),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        x = self.model(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
