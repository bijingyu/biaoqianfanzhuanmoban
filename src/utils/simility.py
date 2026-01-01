import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KernelDensity
from sklearn.neighbors import NearestNeighbors

# 全局设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1024  # 根据显存调整


def GetSimilarity(source, target, mode='euclidean', cluster_num=2):
    # 类型统一转换
    source = _convert_to_tensor(source)
    target = _convert_to_tensor(target)

    dispatch_dict = {
        'euclidean': lambda s, t: -euclidean_distance(s, t),
        'mahalanobis': lambda s, t: -mahalanobis_distance(s, t),
        'kde': lambda s, t: kernel_density_estimation(s, t),
        'rbf': lambda s, t: rbf_kernel_similarity(s, t),
        'kl': lambda s, t: kl_divergence(s, t),
        'js': lambda s, t: js_divergence(s, t),
        'cluster': lambda s, t: -cluster_distance(s, t, cluster_num),
        'FluID': lambda s, t: -knn_similarity(s, t),
        'FluID-random': lambda s, t: -knn_similarity(s, t),
    }

    if mode not in dispatch_dict:
        raise ValueError(f"Unsupported mode: {mode}")

    result = dispatch_dict[mode](source, target)
    return torch.tensor(result) if not isinstance(result, torch.Tensor) else result


# 变为Tensor计算
def _convert_to_tensor(data):
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data).float().to(DEVICE)
    if isinstance(data, torch.Tensor):
        return data.float().to(DEVICE)
    raise TypeError("Unsupported data type")


# 分块计算
def _batch_processing(func, source, target, batch_size=BATCH_SIZE):
    results = []
    for i in range(0, len(source), batch_size):
        batch = source[i:i + batch_size]
        results.append(func(batch, target))
    return torch.cat(results).cpu().numpy()


# 欧氏距离
def euclidean_distance(feature_source, feature_target):
    def _compute(batch_feature, target):
        batch_feature = batch_feature.float()
        target = target.float()
        dist_sq = torch.cdist(batch_feature, target).pow(2)
        return dist_sq.min(dim=1)[0].sqrt()

    feature_src = _standardize(feature_source)
    feature_trg = _standardize(feature_target)
    return _batch_processing(_compute, feature_src, feature_trg)


# 马氏距离
def mahalanobis_distance(feature_source, feature_target):
    feature_src = feature_source.float()
    feature_trg = feature_target.float()

    target_centered = feature_trg - feature_trg.mean(dim=0)
    cov = torch.cov(target_centered.T) + 1e-6 * torch.eye(feature_trg.shape[1], device=DEVICE)
    inv_cov = torch.linalg.pinv(cov)

    # 分批次计算
    delta = feature_src - feature_trg.mean(dim=0)
    result = torch.einsum('ni,ij,nj->n', delta, inv_cov, delta).sqrt()
    return result.cpu().numpy()


# 核相似度
def kernel_density_estimation(feature_source, feature_target, bandwidth='scott'):
    feature_src = feature_source.cpu().numpy()
    feature_trg = feature_target.cpu().numpy()

    kde = KernelDensity(bandwidth=bandwidth)
    kde.fit(StandardScaler().fit_transform(feature_trg))
    return kde.score_samples(StandardScaler().fit_transform(feature_src))


def rbf_kernel_similarity(feature_source, feature_target, sigma=1.0):
    def _compute(batch_feature, target):
        dist_sq = torch.cdist(batch_feature, target).pow(2)
        return torch.exp(-dist_sq / (2 * sigma ** 2)).mean(dim=1)

    feature_src = _standardize(feature_source)
    feature_trg = _standardize(feature_target)
    return _batch_processing(_compute, feature_src, feature_trg)


# kl散度
def kl_divergence(logit_source, logit_target, eps=1e-8):
    logit_src = torch.tensor(logit_source) if not isinstance(logit_source, torch.Tensor) else logit_source
    logit_tgt = torch.tensor(logit_target) if not isinstance(logit_target, torch.Tensor) else logit_target

    prob_src = F.softmax(logit_src, dim=1)
    prob_src = torch.clamp(prob_src, min=eps)

    prob_tgt = F.softmax(logit_tgt, dim=1)
    prob_tgt = prob_tgt.mean(dim=0)
    prob_tgt = torch.clamp(prob_tgt, min=eps)

    kl = prob_src * (torch.log(prob_src) - torch.log(prob_tgt))
    kl = torch.sum(kl, dim=1).cpu().numpy()
    return kl


# js散度
def js_divergence(logit_source, logit_target, eps=1e-8):
    logit_src = torch.tensor(logit_source) if not isinstance(logit_source, torch.Tensor) else logit_source
    logit_trg = torch.tensor(logit_target) if not isinstance(logit_target, torch.Tensor) else logit_target

    P = F.softmax(logit_src, dim=1)
    P = torch.clamp(P, min=eps)
    Q = F.softmax(logit_trg, dim=1).mean(dim=0)
    Q = torch.clamp(Q, min=eps)
    M = 0.5 * (P + Q)
    result = 0.5 * (F.kl_div(M.log(), P, reduction='none').sum(1) +
                    F.kl_div(M.log(), Q, reduction='none').sum(1)).cpu().numpy()
    return result


# 计算最近簇中心距离
def cluster_distance(feature, feature_target, cluster_num):
    feature = feature.cpu().numpy()
    target = feature_target.cpu().numpy()

    kmeans = KMeans(n_clusters=cluster_num)
    kmeans.fit(target)
    return np.linalg.norm(feature - kmeans.cluster_centers_[kmeans.predict(feature)], axis=1)


# 标准化
def _standardize(data):
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    return (data - data.mean(dim=0)) / (data.std(dim=0) + 1e-8)


def knn_similarity(feature_source, feature_target, k=10):
    feature_trg = feature_target[np.random.choice(feature_target.shape[0], int(feature_target.shape[0] * 0.2), replace=False)]

    knn = NearestNeighbors(n_neighbors=k)
    knn.fit(feature_trg)
    distances, _ = knn.kneighbors(feature_source)

    max_distance = np.max(distances, axis=1)
    min_distance = np.min(distances, axis=1)

    distance = distances.mean(axis=1)

    similarity = 1 - ((distance - min_distance) / (max_distance - min_distance))
    return similarity ** 2


if __name__ == '__main__':
    np.random.seed(42)

    a = np.random.randn(1000, 32)
    b = np.random.randn(500, 32)
    orig_euclidean = euclidean_distance(a, b)  # 假设这是原始实现

    # 修改后结果
    a_tensor = torch.from_numpy(a).to(DEVICE)
    b_tensor = torch.from_numpy(b).to(DEVICE)
    new_euclidean = euclidean_distance(a_tensor, b_tensor)

    # 验证误差
    max_error = np.max(np.abs(orig_euclidean - new_euclidean))
    print(f"欧氏距离最大误差: {max_error:.2e}")  # 应小于1e-6
