import numpy as np
import torch.nn.functional as F
from src.utils.simility import GetSimilarity
from src.config import *
from src.dataset.MNIST.GetData import GetDataLoader
import os


def save_label(data_label, predict_label, file_name):
    # 要新建文件夹
    os.makedirs('./result/label/', exist_ok=True)
    result = np.concatenate([data_label, predict_label], axis=0)
    np.save(f'./result/label/{file_name}.npy', result)


def active_select(clients, file_name, data_label=None, top_k=0.2):
    # 收集客户端数据
    client_similarity = torch.stack([client.similarity for client in clients])
    client_logit = torch.stack([client.teacher_logit for client in clients])
    data_num = len(data_label)

    # 计算选择数量
    select_num = max(1, int(len(clients) * top_k))

    # 根据相似度选择
    _, topk_indices = torch.topk(client_similarity.T, k=select_num, largest=True)  # (N, K)
    data_indices = torch.arange(data_num).unsqueeze(1)  # (N, 1)
    logits = client_logit[topk_indices, data_indices, :]  # (K, N, CLASS)

    # 伪标签
    pred_labels = torch.argmax(logits, dim=2)  # (K, N)
    # 委员会投票
    pred_one_hot = F.one_hot(pred_labels, num_classes=CLASS).float()  # (K, N, CLASS)
    counts = pred_one_hot.sum(dim=1)  # (K, CLASS)
    majority_labels = torch.argmax(counts, dim=1)  # (K)

    # 掩码，第二次筛选
    mask = (pred_labels == majority_labels.unsqueeze(1))  # (K, N)
    valid_mask_sum = mask.sum(dim=1)
    no_valid = (valid_mask_sum == 0)
    if no_valid.any():
        mask[no_valid] = True
        valid_mask_sum[no_valid] = select_num
    expanded_mask = mask.unsqueeze(2).expand_as(logits)  # (N, k, CLASS)
    # 聚合知识
    aggregated_logit = (logits * expanded_mask).sum(dim=1) / valid_mask_sum.unsqueeze(1)

    # 伪标签核真实标签对比
    data_indices_flat = torch.arange(data_num).view(-1, 1).expand(-1, select_num).flatten()
    client_indices_flat = topk_indices.flatten()
    mask_flat = mask.flatten()
    valid = mask_flat.nonzero(as_tuple=True)[0]
    label_records = torch.full((data_num, len(clients)), -1, dtype=torch.long)
    label_records[data_indices_flat[valid], client_indices_flat[valid]] = pred_labels.flatten()[valid]

    data = np.array(data_label)
    save_label(data_label=data, predict_label=label_records[:, 0], file_name=file_name)

    return aggregated_logit


def get_information(student_dataset, models, mode='avg', cluster_num=2, teacher_dataset=None):
    teacher_dataloader = GetDataLoader(dataset=teacher_dataset, shuffle=False, drop_last=False, batch_size=BATCH_SIZE)
    student_dataloader = GetDataLoader(dataset=student_dataset, shuffle=False, drop_last=False, batch_size=1000)

    def extract_features(dataloader, model):
        model.eval()
        features = []
        logits = []
        with torch.no_grad():
            for data_batch in dataloader:
                datas = data_batch[0].to(DEVICE)
                feats, logit = model(datas)
                features.append(feats.cpu().detach())
                logits.append(logit.cpu().detach())
            return torch.cat(features, dim=0), torch.cat(logits, dim=0)

    # 计算私有/全局特征
    global_feature, global_logit = extract_features(student_dataloader, models)  # 提取全局模型输出

    # 计算相似度
    if mode not in ['FedDF', 'DS-FL', 'FedDF-random', 'DS-FL-random', 'Fed-ET', 'Fed-ET-random']:
        privacy_feature, _ = extract_features(teacher_dataloader, models)
        similarity = GetSimilarity(global_feature.numpy(), privacy_feature.numpy(), mode=mode, cluster_num=cluster_num)
        return global_logit, similarity
    else:
        return global_logit, None


def Average_aggregated(clients, data_label, file_name, topk=1.0):
    torch.manual_seed(42)  # 固定随机种子

    client_logits = torch.stack([client.teacher_logit for client in clients], dim=0)  # (C, N, K)
    select_number = max(1, int(len(clients) * topk))
    select_indices = torch.randperm(len(clients))[:select_number]

    selected_logits = client_logits[select_indices]  # (C, N, K)
    aggregate_logit = selected_logits.mean(dim=0)

    pseudo_label = torch.argmax(aggregate_logit, dim=1).cpu().numpy()
    save_label(data_label, pseudo_label, file_name)
    return aggregate_logit


def FluID_aggregated(clients, data_label, file_name, topk=1.0, eps=1e-6):
    torch.manual_seed(42)

    client_logits = torch.stack([client.teacher_logit for client in clients], dim=0)
    weights = torch.stack([client.similarity for client in clients], dim=0)  # (C, N)

    select_number = max(1, int(len(clients) * topk))
    select_indices = torch.randperm(len(clients))[:select_number]

    selected_logits = client_logits[select_indices]  # (C, N, K)
    selected_weights = weights[select_indices]  # (C, N)

    selected_weights = selected_weights + eps
    selected_weights = selected_weights / selected_weights.sum(dim=0, keepdim=True)

    agg_logit = torch.einsum('cn, cnk -> nk', selected_weights.float(), selected_logits.float())

    pseudo_label = torch.argmax(agg_logit, dim=1).cpu().numpy()
    save_label(data_label, pseudo_label, file_name)
    return agg_logit


def ERA_aggregated(clients, data_label, file_name, topk=1.0, temperature=0.1):
    torch.manual_seed(42)

    temperature = max(temperature, 1e-6)
    client_logits = torch.stack([client.teacher_logit / temperature for client in clients], dim=0)  # (C, N, K)

    select_number = max(1, int(len(clients) * topk))
    select_indices = torch.randperm(len(clients))[:select_number]

    selected_logit = client_logits[select_indices]  # (C, N, K)
    aggregate_logit = torch.logsumexp(selected_logit, dim=0)
    aggregate_logit = torch.softmax(aggregate_logit, dim=1)

    pseudo_label = torch.argmax(aggregate_logit, dim=1).cpu().numpy()
    save_label(data_label, pseudo_label, file_name)
    return aggregate_logit


def FedET_aggregated(clients, data_label, file_name, topk=1.0, eps=1e-6):
    torch.manual_seed(42)

    client_logits = torch.stack([client.teacher_logit for client in clients], dim=0)  # (C, N, K)
    select_number = max(1, int(len(clients) * topk))
    select_indices = torch.randperm(len(clients))[:select_number]

    variances = torch.var(client_logits, dim=1).mean(dim=1)  # (C,)
    inverse_variances = 1 / (variances + eps)

    selected_logits = client_logits[select_indices]
    selected_inv_var = inverse_variances[select_indices]
    weights = selected_inv_var / selected_inv_var.sum()

    agg_logit = torch.einsum('c, cnk -> nk', weights.float(), selected_logits.float())

    pseudo_label = torch.argmax(agg_logit, dim=1).cpu().numpy()
    save_label(data_label, pseudo_label, file_name)
    return agg_logit, select_indices


def get_aggregated_logit(algorithm, clients, data_label, file_name, topk):
    if algorithm in ['euclidean', 'mahalanobis', 'kde', 'cluster']:
        return active_select(clients=clients, top_k=topk, data_label=data_label, file_name=file_name)
    elif algorithm in ['fluid']:
        return FluID_aggregated(clients=clients, data_label=data_label, file_name=file_name)
    elif algorithm in ['FedFD']:
        return Average_aggregated(clients=clients, data_label=data_label, file_name=file_name, topk=topk)
