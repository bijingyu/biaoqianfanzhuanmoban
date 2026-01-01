import torch
import torch.nn as nn
# from torch.autograd import Variable


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, num_classes=10, mode='mean', alpha=None, class_counts=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.num_classes = num_classes
        self.mode = mode
        if alpha is None and class_counts is not None:
            total = class_counts.sum()
            alpha = total / (num_classes * class_counts)  # 逆频率归一化
            alpha = alpha / alpha.sum()  # 可选：归一化
        self.alpha = alpha

    # def _compute_alpha(self, target):
    #     """
    #     根据目标标签计算alpha值
    #     """
    #     # 计算每个类别的出现次数
    #     class_counts = torch.histc(target.float(), bins=self.num_classes, min=0, max=self.num_classes - 1)
    #     # 添加一个小数以避免零除
    #     class_counts = class_counts + 1e-6
    #     # 计算逆频率
    #     beta = class_counts.sum() / class_counts
    #     # 计算alpha值
    #     alpha = 1 / (1 + beta.log())
    #     return alpha

    def forward(self, predict, target):
        # 确保predict是softmax后的概率
        if target.dim() == 1:
            target = target.view(-1, 1)
            target_onehot = torch.zeros_like(predict)
            target_onehot.scatter_(1, target, 1)  # 独热编码
        else:
            target_onehot = target

        # 计算真实类别的概率
        p_t = torch.sum(predict * target_onehot, dim=1)  # [B]
        ce_loss = -torch.log(p_t + 1e-6)  # 防止log(0)

        # 计算Focal Weight
        focal_weight = (1 - p_t) ** self.gamma

        # 计算alpha权重
        if self.alpha is not None:

            alpha = torch.tensor(self.alpha).to(predict.device).unsqueeze(0).repeat(predict.size(0), 1)
            alpha_current = torch.sum(alpha * target_onehot, dim=1)
        else:
            alpha_current = 1.0

        # 计算最终的focal loss
        focal_loss = focal_weight * alpha_current * ce_loss

        if self.mode == 'mean':
            return focal_loss.mean()
        elif self.mode == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


if __name__ == '__main__':
    # 样本数据
    predict = torch.randn(32, 10)
    predict = torch.softmax(predict, dim=1)  # 进行softmax处理
    target = torch.randint(0, 10, (32,))  # 一维类别标签

    # 定义FocalLoss，不传入alpha，自动计算
    criterion = FocalLoss(gamma=2, num_classes=10, mode='mean')

    # 计算损失
    loss = criterion(predict, target)
    print(f"Loss: {loss.item()}")