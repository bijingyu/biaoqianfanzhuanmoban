import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, z_dim, num_classes, img_channels=3, img_size=32):
        super(Generator, self).__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.img_size = img_size

        # 嵌入层处理噪声和标签
        self.z_emb = nn.Linear(z_dim, 128)
        self.y_emb = nn.Embedding(num_classes, 128)

        # 生成网络
        self.fc = nn.Sequential(
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(512),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(1024),
        )

        # 转换为图像尺寸
        self.to_img = nn.Sequential(
            nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=1, padding=0),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(512),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(256),
            nn.ConvTranspose2d(256, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, z, y):
        z_embedded = self.z_emb(z)
        y_embedded = self.y_emb(y)
        combined = torch.cat([z_embedded, y_embedded], dim=1)
        out = self.fc(combined)
        out = out.view(out.size(0), 1024, 1, 1)
        img = self.to_img(out)
        return img
