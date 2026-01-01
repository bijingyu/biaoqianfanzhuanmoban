# src/utils/label_reversal.py
import torch
import numpy as np

def reverse_labels(labels, reverse_type="random", reverse_ratio=0.5, num_classes=10):
    """
    标签反转核心函数
    Args:
        labels: 原始标签（tensor/numpy）
        reverse_type: 反转类型 
            - "random": 随机翻转指定比例的标签
            - "flip_all": 全部标签翻转（如0↔1, 2↔3...）
            - "fixed": 固定映射（如0→1，1→0，其他不变）
        reverse_ratio: 仅random模式生效，翻转比例
        num_classes: 总类别数
    Returns:
        reversed_labels: 翻转后的标签
    """
    if isinstance(labels, torch.Tensor):
        labels_np = labels.cpu().numpy()
    else:
        labels_np = labels.copy()
    
    reversed_labels = labels_np.copy()
    
    if reverse_type == "random":
        # 随机选择部分样本翻转标签
        mask = np.random.choice([True, False], size=len(labels_np), p=[reverse_ratio, 1-reverse_ratio])
        for i in np.where(mask)[0]:
            # 随机选一个不同的标签
            available_labels = [c for c in range(num_classes) if c != labels_np[i]]
            reversed_labels[i] = np.random.choice(available_labels)
    
    elif reverse_type == "flip_all":
        # 全部标签翻转（对称翻转）
        reversed_labels = (num_classes - 1) - labels_np
    
    elif reverse_type == "fixed":
        # 固定映射（示例：0↔1，其他不变）
        flip_map = {0:1, 1:0}
        for i in range(len(labels_np)):
            if labels_np[i] in flip_map:
                reversed_labels[i] = flip_map[labels_np[i]]
    
    # 转回tensor（如果输入是tensor）
    if isinstance(labels, torch.Tensor):
        reversed_labels = torch.tensor(reversed_labels).to(labels.device)
    
    return reversed_labels