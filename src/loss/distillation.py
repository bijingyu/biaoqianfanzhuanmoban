import torch.nn as nn
import torch.nn.functional as F

from src.config import *


# 蒸馏损失
class Teacher2StudentLoss(nn.Module):
    def __init__(self, reduction='mean', temperature=1, alpha=1):
        super(Teacher2StudentLoss, self).__init__()
        self.reduction = reduction
        self.temperature = temperature
        self.alpha = alpha

    def forward(self, client_logit, targets, teacher_logit=None):
        client_logit = client_logit.cpu()
        targets = targets.cpu()
        if teacher_logit is not None:
            teacher_logit = teacher_logit.cpu()

        if teacher_logit is not None:
            student_soft = F.log_softmax(client_logit / self.temperature, dim=1)
            teacher_logit = F.softmax(teacher_logit / self.temperature, dim=1)  # 学生软标签 -> 概率+蒸馏温度
            kl_loss = F.kl_div(student_soft, teacher_logit.detach(), reduction='batchmean') * (self.temperature ** 2)
        else:
            kl_loss = 0

        # 计算交叉熵损失
        argmax_targets = targets.argmax(dim=1) if targets.dim() > 1 else targets
        ce_loss = F.cross_entropy(client_logit, argmax_targets, reduction=self.reduction)
        if teacher_logit is not None:
            loss = ce_loss * self.alpha + kl_loss * (1 - self.alpha)
        else:
            loss = ce_loss
        return loss


class KLoss(nn.Module):
    def __init__(self, temperature=1, reduction='mean'):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
        self.index = 0

    def forward(self, student_logit, soft_labels):
        student_log_probs = F.log_softmax(student_logit / self.temperature, dim=1)
        loss = F.kl_div(student_log_probs, soft_labels.detach(), reduction=self.reduction) * (self.temperature ** 2)
        return loss


class SoftCrossEntropyLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, client_logit, targets=None, teacher_logit=None):
        # 确保output和targets是logits
        q = F.log_softmax(client_logit, dim=1)
        p = F.softmax(teacher_logit, dim=1)

        # 计算每个样本的损失：sum(p * log(q))，并取负
        per_sample_loss = -torch.sum(p * q, dim=1)

        # 根据reduction类型处理
        if self.reduction == 'mean':
            loss = torch.mean(per_sample_loss)
        elif self.reduction == 'sum':
            loss = torch.sum(per_sample_loss)
        elif self.reduction == 'none':
            loss = per_sample_loss
        else:
            raise ValueError(f"Invalid reduction mode: {self.reduction}. Expected 'mean', 'sum', or 'none'.")

        # 按温度平方缩放损失（遵循知识蒸馏中的常见做法）
        return loss
