import torch
import torch.nn.functional as F


# 判断是否为one-hot编码
def is_one_hot(labels, class_num):
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels)

    if labels.dim() != 2:
        return False

    if labels.shape[1] != class_num:
        return False

    # 按行做出判断
    is_binary = torch.all(torch.logical_or(labels == 0, labels == 1), dim=1)
    is_sum = (labels.sum(dim=1) == 1)
    is_max = (labels.max(dim=1)[0] == 1)

    result = is_binary & is_sum & is_max
    return result


def one_hot(labels, num_classes):
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels)

    if not is_one_hot(labels, num_classes):
        labels = F.one_hot(labels.clone().detach(), num_classes=num_classes)
        return labels
    else:
        return labels

#
# if __name__ == '__main__':
#     label = torch.tensor([[0.2, 0.5, 0.3], [0, 1, 0], [0, 0, 1]])
#     print(is_one_hot(label, class_num=3))  # 输出: tensor([False,  True,  True])
#
#     label_int = 5
#     print(is_one_hot(label_int, class_num=3))  # 输出: False
#
#     label_one_hot = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
#     print(is_one_hot(label_one_hot, class_num=3))  # 输出: tensor([ True,  True,  True])