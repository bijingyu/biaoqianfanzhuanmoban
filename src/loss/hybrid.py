import torch.nn as nn
from src.config import *


class HybridWeightLoss(nn.Module):
    def __init__(self, temperature=5, gamma=1, use_weight=True):
        """
        :param temperature: 蒸馏温度
        :param gamma: 权重指数调节
        :param use_weight: 是否启用权重机制
        """
        super(HybridWeightLoss, self).__init__()
        self.temperature = temperature
        self.gamma = gamma
        self.use_weight = use_weight

    def forward(self, logits, targets, scores, is_federated_mask):
        """
        :param logits: 模型输出 logits，shape (N, C)
        :param targets: 伪标签（硬或软），shape (N,) or (N, C)
        :param scores: 每个样本的置信权重，shape (N,)
        :param is_federated_mask: Bool Tensor，标记哪些样本来自联邦伪标签，shape (N,)
        """
        device = logits.device
        scores = torch.tensor(scores, dtype=torch.float32, device=device) if not isinstance(scores, torch.Tensor) else scores

        is_federated_mask = is_federated_mask.bool()
        is_teacher_mask = ~is_federated_mask

        # 教师损失
        teacher_logits = logits[is_teacher_mask]
        teacher_targets = targets[is_teacher_mask]
        teacher_loss = self._computed_teacher_loss(teacher_logits, teacher_targets).mean() if len(teacher_logits) > 0 else torch.tensor(0.0, device=device)

        # 伪标签损失
        federated_logits = logits[is_federated_mask]
        federated_targets = targets[is_federated_mask]
        federated_scores = scores[is_federated_mask]

        if len(federated_logits) > 0:
            federated_loss = self._computed_federated_loss(federated_logits, federated_targets)
            if self.use_weight:
                federated_scores = federated_scores ** self.gamma
                norm_weight = torch.sigmoid(federated_scores)
                federated_loss = (federated_loss * norm_weight).sum()
            else:
                federated_loss = federated_loss.mean()
        else:
            federated_loss = torch.tensor(0.0, device=device)

        total_loss = teacher_loss + federated_loss
        return total_loss

    @staticmethod
    def _computed_teacher_loss(logit, target):
        loss = torch.nn.functional.cross_entropy(logit, target, reduction='none') if target.dim() == 1 else (
            torch.nn.functional.cross_entropy(logit, target.argmax(dim=1), reduction='none'))
        return loss

    def _computed_federated_loss(self, logit, target):
        if target.dim() == 1:
            loss = torch.nn.functional.cross_entropy(logit, target, reduction='none')
        else:
            logit_prob = torch.log_softmax(logit / self.temperature, dim=1)
            target_prob = torch.softmax(target / self.temperature, dim=1)
            loss = torch.nn.functional.kl_div(logit_prob, target_prob, reduction='none') * (self.temperature ** 2)
            loss = loss.sum(dim=1)
        return loss


def compute_consistency(logit_list: torch.Tensor):
    N, T = logit_list.shape
    device = logit_list.device

    change_count = torch.zeros(N, device=device)
    for t in range(T - 1):
        change = (logit_list[:, t] != logit_list[:, t + 1]).float()
        change_count += change
    sample_consistency = 1.0 - change_count / (T - 1 + 1e-10)

    same_last_two = (logit_list[:, -1] == logit_list[:, -2]).float()
    overall_latest_consistency = same_last_two.mean().item()

    return sample_consistency, overall_latest_consistency
