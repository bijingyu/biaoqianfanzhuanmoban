import torch.nn as nn
import torch.nn.functional as F


class DiversityLoss(nn.Module):
    def __init__(self, reduction='mean', temperature=1, diversity_loss=None):
        super(DiversityLoss, self).__init__()
        self.reduction = reduction
        self.temperature = temperature
        self.diversity_loss = diversity_loss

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
        loss = kl_loss + self.diversity_loss
        return loss
