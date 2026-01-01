import numpy as np
import torch.nn

from src.config import *
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import matthews_corrcoef
from src.utils.simility import mahalanobis_distance


# 提取特征，知识，标签
@torch.inference_mode()
def extract_feature(model, dataloader):
    model = model.to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss(reduction='mean')
    model.eval()
    logits, features, targets, loss = [], [], [], 0.0

    for batch in dataloader:
        data, batch_target = batch[:2]
        data = data.to(DEVICE, non_blocking=True)

        feature, logit = model(data)
        loss += criterion(logit, batch_target)
        logits.append(logit)
        features.append(feature)
        targets.append(batch_target)  # 正确追加张量

        del data, feature, logit

    # 确保所有元素是张量后再拼接
    logits = torch.cat(logits, dim=0)
    targets = torch.cat(targets, dim=0)
    features = torch.cat(features, dim=0)
    loss = loss / len(dataloader)

    return logits.cpu(), targets.cpu(), features.cpu(), loss


# 评估模型性能，基础指标
def evaluating_model_performance(target, predict):
    test_accuracy = accuracy_score(target, predict)  # 准确率
    test_mcc = matthews_corrcoef(target, predict)  # MCC
    test_precision = precision_score(target, predict, average='macro', zero_division=0)  # 精确率
    test_recall = recall_score(target, predict, average='macro')  # 召回率
    test_f1 = f1_score(target, predict, average='macro')  # F1-score
    result = [test_accuracy, test_precision, test_recall, test_f1, test_mcc]
    return result


# 计算ad覆盖范围
def get_ad_mask(train_feature, test_feature, percentile=60):
    train_feat = train_feature.numpy()
    test_feat = test_feature.numpy()
    train_distance = mahalanobis_distance(torch.tensor(train_feat).to(DEVICE), torch.tensor(train_feat).to(DEVICE))
    threshold = np.percentile(train_distance, percentile)
    test_distance = mahalanobis_distance(torch.tensor(test_feat).to(DEVICE), torch.tensor(train_feat).to(DEVICE))
    mask = test_distance <= threshold
    return mask


# 测试函数
def evaluate(model, test_loader, train_dataloader, mode='common'):
    test_logits, test_targets, test_features, loss = extract_feature(model, test_loader)

    test_predict = torch.argmax(test_logits, dim=1).numpy()
    test_targets = test_targets.numpy()

    test_result = evaluating_model_performance(test_targets, test_predict)

    if mode == 'no_ad':
        return test_result
    if mode == 'common':
        return test_result[0], loss

    _, _, train_features, _ = extract_feature(model, train_dataloader)

    mask = get_ad_mask(train_features, test_features)
    ad_coverage = (np.sum(mask) / len(mask)) * 100
    result_in_ad = evaluating_model_performance(test_targets[mask], test_predict[mask])
    result_in_ad = [ad_coverage] + result_in_ad

    if mode == 'complex':
        return test_result, result_in_ad

    if mode == 'full':
        test_confusion_matrix = confusion_matrix(test_targets, test_predict)  # 混淆矩阵
        return test_result, result_in_ad, test_confusion_matrix


def get_mask_indices(model, test_loader, train_dataloader):
    _, _, test_features, _ = extract_feature(model, test_loader)
    _, _, train_features, _ = extract_feature(model, train_dataloader)
    mask = get_ad_mask(train_features, test_features)
    mask = np.where(mask)[0]
    return mask
